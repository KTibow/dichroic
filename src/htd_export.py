"""Export an HTDemucs-family student (src/htd_student.py) for deployment: static fp32 ONNX, fp16 ONNX and LiteRT.

    python src/htd_export.py <trained core.onnx> <name> <out_dir> --calib loud_song.flac [--check other_song.flac] [--skip_tflite]

The exported graph computes exactly what HTDStudent.core computes, rewritten so every runtime takes it whole:
  - DConv's 1-D convolutions over time become (1, k) 2-D convolutions on the [B, C, F, T] map (no per-row reshape);
    their GroupNorm(1) normalizes over (C, T) per frequency row, as before.
  - Attention splits Q/K/V by slicing, so no tensor has more than 4 dims (LiteRT's WebGPU delegate rejects rank 5).
  - fp16 safety. Each normalization (the input's, GroupNorm, LayerNorm) multiplies its input by a fixed power of two
    before squaring and uses eps * scale^2, which leaves the result unchanged in exact arithmetic but keeps squares and
    sums inside fp16's range. Unscaled, HTDemucs-family graphs overflow fp16 on loud songs (the input statistics of a
    loud chunk sum past 65504; the transformer's GroupNorm sees |x| near 2000). Scales come from the largest
    activation each norm sees on a calibration song, kept 16x below fp16's limit after squaring; the fp16 ONNX
    also keeps the normalization statistics in fp32.
"""
import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from htd_student import STUDENTS, from_onnx  # noqa: E402


class Norm(nn.Module):
    """Normalize over `dims` (mean 0, var 1, eps 1e-5), optionally affine on `ch_dim`, with input pre-scaling."""

    def __init__(self, dims, weight=None, bias=None, ch_shape=None, eps=1e-5, plain=False):
        super().__init__()
        self.dims, self.eps, self.plain = dims, eps, plain
        self.register_buffer("scale", torch.tensor(1.0))
        self.weight = None if weight is None else nn.Parameter(weight.detach().clone().reshape(ch_shape))
        self.bias = None if bias is None else nn.Parameter(bias.detach().clone().reshape(ch_shape))
        self.amax = 0.0  # calibration

    def forward(self, x):
        if not torch.jit.is_tracing() and not torch.onnx.is_in_onnx_export():
            self.amax = max(self.amax, float(x.detach().abs().max()))
        xs = x * self.scale
        m = xs.mean(self.dims, keepdim=True)
        d = xs - m
        v = (d * d).mean(self.dims, keepdim=True)
        y = d / torch.sqrt(v + self.eps * self.scale * self.scale)
        if self.weight is not None:
            y = y * self.weight + self.bias
        return y


class DConvBlock2d(nn.Module):
    def __init__(self, b):
        super().__init__()
        c1, c2 = b.conv1, b.conv2
        d = c1.dilation[0]
        self.conv1 = nn.Conv2d(c1.in_channels, c1.out_channels, (1, 3), dilation=(1, d), padding=(0, d))
        self.conv1.weight.data = c1.weight.data.unsqueeze(2).clone()
        self.conv1.bias.data = c1.bias.data.clone()
        self.conv2 = nn.Conv2d(c2.in_channels, c2.out_channels, 1)
        self.conv2.weight.data = c2.weight.data.unsqueeze(2).clone()
        self.conv2.bias.data = c2.bias.data.clone()
        # GroupNorm(1) over (C, T) of each frequency row of [B, C, F, T]; None / Identity if GroupNorm was folded
        live = lambda n: getattr(n, "weight", None) is not None
        self.norm1 = Norm((1, 3), b.norm1.weight, b.norm1.bias, (1, -1, 1, 1)) if live(b.norm1) else nn.Identity()
        self.norm2 = Norm((1, 3), b.norm2.weight, b.norm2.bias, (1, -1, 1, 1)) if live(b.norm2) else nn.Identity()
        self.act_name = getattr(b, "act_name", "gelu")
        self.scale = nn.Parameter(b.scale.detach().clone().reshape(1, -1, 1, 1))

    def forward(self, x):
        h1 = self.norm1(self.conv1(x))
        h1 = F.relu(h1) if self.act_name == "relu" else F.gelu(h1)
        h = self.norm2(self.conv2(h1))
        a, g = h.chunk(2, 1)
        return x + self.scale * (a * torch.sigmoid(g))


class Enc(nn.Module):
    def __init__(self, e):
        super().__init__()
        self.conv, self.rewrite = e.conv, e.rewrite
        self.dconv = nn.ModuleList([DConvBlock2d(b) for b in e.dconv.layers]) if e.dconv is not None else nn.ModuleList()

    def forward(self, x):
        y = F.gelu(self.conv(x))
        for b in self.dconv:
            y = b(y)
        a, g = self.rewrite(y).chunk(2, 1)
        return a * torch.sigmoid(g)


class Dec(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.rewrite, self.conv_tr, self.last = d.rewrite, d.conv_tr, d.last
        dc = getattr(d, "dconv", None)
        self.dconv = nn.ModuleList([DConvBlock2d(b) for b in dc.layers]) if dc is not None else nn.ModuleList()

    def forward(self, x, skip):
        a, g = self.rewrite(x + skip).chunk(2, 1)
        y = a * torch.sigmoid(g)
        for b in self.dconv:
            y = b(y)
        z = self.conv_tr(y)
        z = z[:, :, 2:-2, :]
        return z if self.last else F.gelu(z)


class Attn(nn.Module):
    def __init__(self, l):
        super().__init__()
        C = l.in_proj_weight.shape[1]
        H = getattr(l, "H", None) or l.num_heads
        self.H, self.dh = H, C // H
        self.norm1 = Norm((2,), l.norm1.weight, l.norm1.bias, (1, 1, -1))
        self.norm2 = Norm((2,), l.norm2.weight, l.norm2.bias, (1, 1, -1))
        self.norm_out = Norm((1, 2), l.norm_out.weight, l.norm_out.bias, (1, 1, -1))  # GroupNorm(1) over (S, C)
        w, b = l.in_proj_weight.detach(), l.in_proj_bias.detach()
        self.q, self.k, self.v = (nn.Linear(C, C) for _ in range(3))
        for i, lin in enumerate((self.q, self.k, self.v)):
            lin.weight.data = w[i * C:(i + 1) * C].clone()
            lin.bias.data = b[i * C:(i + 1) * C].clone()
        self.out_proj, self.linear1, self.linear2 = l.out_proj, l.linear1, l.linear2
        self.gamma_1 = nn.Parameter(l.gamma_1.detach().clone())
        self.gamma_2 = nn.Parameter(l.gamma_2.detach().clone())

    def heads(self, x):
        B, S, C = x.shape
        return x.reshape(B, S, self.H, self.dh).transpose(1, 2)

    def forward(self, x):
        B, S, C = x.shape
        h = self.norm1(x)
        q, k, v = self.heads(self.q(h) * self.dh ** -0.5), self.heads(self.k(h)), self.heads(self.v(h))
        a = torch.softmax(q @ k.transpose(2, 3), -1) @ v
        x = x + self.gamma_1 * self.out_proj(a.transpose(1, 2).reshape(B, S, C))
        x = x + self.gamma_2 * self.linear2(F.gelu(self.linear1(self.norm2(x))))
        return self.norm_out(x)


class ExportCore(nn.Module):
    """HTDStudent.core, deployment form. [1, 4, dim_f, 336] -> [1, 4, dim_f, 336]."""

    def __init__(self, m):
        super().__init__()
        self.tpool = m.tpool
        self.innorm = Norm((1, 2, 3), plain=True, eps=0.0)
        self.encoder = nn.ModuleList([Enc(e) for e in m.encoder])
        self.decoder = nn.ModuleList([Dec(d) for d in m.decoder])
        self.freq_emb = m.freq_emb
        self.up_proj, self.down_proj = m.up_proj, m.down_proj
        self.norm_in = Norm((2,), m.norm_in.weight, m.norm_in.bias, (1, 1, -1))
        self.bot_layers = nn.ModuleList([Attn(l) for l in m.bot_layers])
        self.register_buffer("pe2", m.pe2.clone())

    def forward(self, x):
        B = x.shape[0]
        x = x * (1 / 64)
        # the original: mean, std = sqrt(var + 1e-12), h = (x - mean) / (std + 1e-5); kept exactly, with scaling
        s = self.innorm.scale
        if not torch.onnx.is_in_onnx_export():
            self.innorm.amax = max(self.innorm.amax, float(x.detach().abs().max()))
        xs = x * s
        mean_s = xs.mean((1, 2, 3), keepdim=True)
        d = xs - mean_s
        std_s = torch.sqrt((d * d).mean((1, 2, 3), keepdim=True) + 1e-12 * s * s)
        h = d / (std_s + 1e-5 * s)
        skips = []
        for i, e in enumerate(self.encoder):
            h = e(h)
            if i == 0:
                h = h + self.freq_emb
            skips.append(h)
        _, C, Fr, T = h.shape
        if self.tpool > 1:
            Tp = T // self.tpool
            tok = h.reshape(B * C * Fr, Tp, self.tpool).mean(-1).reshape(B, C, Fr, Tp).permute(0, 3, 2, 1).reshape(B, Tp * Fr, C)
        else:
            Tp = T
            tok = h.permute(0, 3, 2, 1).reshape(B, Tp * Fr, C)
        tok = self.norm_in(self.up_proj(tok)) + self.pe2
        for l in self.bot_layers:
            tok = l(tok)
        h = self.down_proj(tok).reshape(B, Tp, Fr, C).permute(0, 3, 2, 1)
        if self.tpool > 1:
            h = h.reshape(B * C * Fr, Tp, 1).expand(B * C * Fr, Tp, self.tpool).reshape(B, C, Fr, T)
        for d_ in self.decoder:
            h = d_(h, skips.pop())
        return (h * (std_s / s) + mean_s / s) * 64


def calibrate(core, m, wav):
    """Run the song through the export form chunk by chunk, then set each norm's power-of-two input scale."""
    chunk, n_fft = 343040, 4096
    win = torch.hann_window(n_fft)
    with torch.no_grad():
        for s in range(0, wav.shape[1] - chunk + 1, chunk):
            z = torch.stft(torch.from_numpy(wav[:, s:s + chunk]), n_fft, 1024, window=win, center=True, return_complex=True)[:, :m.dim_f]
            core(torch.stack([z.real, z.imag], 1).reshape(1, 4, m.dim_f, -1))
    # largest |x - mean| <= 2 * amax; keep (2 * amax * scale)^2 <= 65504 / 16
    limit = math.sqrt(65504 / 16) / 2
    for n in core.modules():
        if isinstance(n, Norm):
            a = n.amax
            n.scale.fill_(2.0 ** min(0, math.floor(math.log2(limit / max(a, 1e-6)))))
    return {name: (round(n.amax, 2), float(n.scale)) for name, n in core.named_modules() if isinstance(n, Norm)}


def export_model(m, name, out_dir, calib_wav, check_wav=None, skip_tflite=False):
    import copy
    import onnx
    import onnxruntime as ort
    import soundfile as sf

    os.makedirs(out_dir, exist_ok=True)
    m = copy.deepcopy(m).cpu().eval()
    if hasattr(m, "fold_all_fixed_gn_"):
        m.fold_all_fixed_gn_()
    core = ExportCore(m).eval()
    wav = sf.read(calib_wav, dtype="float32", always_2d=True)[0].T.copy()
    scales = calibrate(core, m, wav)

    x = torch.randn(1, 4, m.dim_f, 336) * 30
    with torch.no_grad():
        ref, got = m.core(x), core(x)
    err = float(((ref - got) ** 2).sum() / (ref ** 2).sum())
    print(f"[{name}] export form vs core: {-10 * math.log10(max(err, 1e-30)):.1f} dB SNR")

    fp32 = os.path.join(out_dir, "model.onnx")
    torch.onnx.export(core, x, fp32, input_names=["input"], output_names=["output"], opset_version=17,
                      do_constant_folding=True, dynamo=False)
    import onnxsim
    ms, ok = onnxsim.simplify(onnx.load(fp32))
    assert ok
    onnx.save(ms, fp32)

    from onnxconverter_common import float16
    # Normalization statistics stay fp32: these ops occur only inside the normalizations in this graph.
    m16 = float16.convert_float_to_float16(onnx.load(fp32), keep_io_types=True,
                                           op_block_list=["ReduceMean", "Sub", "Div", "Sqrt", "Pow"])
    fp16 = os.path.join(out_dir, "model_fp16.onnx")
    onnx.save(m16, fp16)

    # check both on the loudest chunk of another song
    if check_wav:
        wav = sf.read(check_wav, dtype="float32", always_2d=True)[0].T.copy()
    chunk = 343040
    starts = range(0, wav.shape[1] - chunk + 1, chunk)
    s = max(starts, key=lambda s: float((wav[:, s:s + chunk] ** 2).mean()))
    z = torch.stft(torch.from_numpy(wav[:, s:s + chunk]), 4096, 1024, window=torch.hann_window(4096), center=True, return_complex=True)[:, :m.dim_f]
    loud = torch.stack([z.real, z.imag], 1).reshape(1, 4, m.dim_f, -1).numpy()
    with torch.no_grad():
        want = m.core(torch.from_numpy(loud)).numpy()
    snr = {}
    for tag, p in (("fp32", fp32), ("fp16", fp16)):
        sess = ort.InferenceSession(p, providers=["CPUExecutionProvider"])
        y = sess.run(None, {"input": loud})[0]
        del sess
        snr[tag] = round(10 * math.log10((want ** 2).sum() / max(((want - y) ** 2).sum(), 1e-30)), 1)
    print(f"[{name}] loudest chunk, ORT CPU vs PyTorch: fp32 {snr['fp32']} dB, fp16 {snr['fp16']} dB")

    # Free PyTorch/ONNX/ORT buffers before spawning onnx2tf (TensorFlow) to stay well within host RAM
    import gc
    del m, core, wav, x, ref, got, ms, m16, z, loud, want, y
    gc.collect()

    if not skip_tflite:
        td = tempfile.mkdtemp(prefix="dichroic_htd_tfl_")
        try:
            onnx2tf = os.path.join(os.path.dirname(sys.executable), "onnx2tf")
            env = os.environ.copy()
            env["MALLOC_ARENA_MAX"] = "2"
            env["TF_NUM_INTRAOP_THREADS"] = "2"
            env["TF_NUM_INTEROP_THREADS"] = "1"
            subprocess.run([onnx2tf, "-i", fp32, "-o", td], check=True, stdout=subprocess.DEVNULL, env=env)
            raw = next(os.path.join(td, f) for f in os.listdir(td) if f.endswith("_float32.tflite"))
            tflfix = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tflfix.py")
            subprocess.run([sys.executable, tflfix, td, raw, os.path.join(out_dir, "model.tflite")], check=True, stdout=subprocess.DEVNULL, env=env)
        finally:
            shutil.rmtree(td, ignore_errors=True)
    return scales, snr


def export(trained_onnx, name, out_dir, calib_wav, check_wav=None, skip_tflite=False):
    m = from_onnx(trained_onnx, name).eval()
    return export_model(m, name, out_dir, calib_wav, check_wav=check_wav, skip_tflite=skip_tflite)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx", help="trained core.onnx (for STUDENTS) or .pt checkpoint (with --pt)")
    ap.add_argument("name")
    ap.add_argument("out_dir")
    ap.add_argument("--pt", action="store_true", help="load SpectralHTDemucsVoc from a .pt checkpoint with cfg+ema/model")
    ap.add_argument("--calib", required=True, help="a loud full song (44.1 kHz stereo) to set the fp16 scales")
    ap.add_argument("--check", help="another loud song: fp32/fp16 are checked on its loudest chunk")
    ap.add_argument("--skip_tflite", action="store_true")
    a = ap.parse_args()
    if a.pt:
        sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
        from htd.arch import HtdConfig, SpectralHTDemucsVoc
        ck = torch.load(a.onnx, map_location="cpu", weights_only=False)
        m = SpectralHTDemucsVoc(HtdConfig.from_dict(ck["cfg"])).eval()
        m.load_state_dict(ck.get("ema", ck.get("model", ck)), strict=True)
        sc, _ = export_model(m, a.name, a.out_dir, a.calib, a.check, a.skip_tflite)
    else:
        assert a.name in STUDENTS, f"Unknown student {a.name}; pass --pt for arbitrary SpectralHTDemucsVoc"
        sc, _ = export(a.onnx, a.name, a.out_dir, a.calib, a.check, a.skip_tflite)
    for k, v in sc.items():
        print(f"  {k or 'input'}: max |x| {v[0]}, scale {v[1]}")
