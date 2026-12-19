You're on a Google Colab Tesla T4. Benchmark the speed of 15 small vocal-separation networks ("HTD students") against
stock HTDemucs and two existing models, Voc_FT_5x and Voc_FT_3x, all in this one session under one protocol. This is a
speed test only. The students run with random weights, because GPU latency doesn't depend on weight values. Don't change
the protocol to make any model look better. If something fails, report the error and traceback; don't work around it
silently.

## 1. Setup

`pip install onnx onnx2torch onnxruntime-gpu onnxconverter-common demucs==4.1.0`. Keep Colab's preinstalled torch.
Record `torch.__version__`, the CUDA version, the driver, the GPU name and the CPU.

## 2. The 15 students: save this exactly as `htd_students.py` and import it. Don't modify it.

Each student is HTDemucs's frequency branch only, vocals only, at reduced width. Waveform `[B, 2, 343040]` (7.78 s,
44.1 kHz stereo) → vocals `[B, 2, 343040]`. `forward` is `stft` → `core` → `istft`.

```python
import math, torch, torch.nn as nn, torch.nn.functional as F

class DConvBlock(nn.Module):  # HTDemucs DConv residual sub-block; norm=False: GroupNorm folded into the convs
    def __init__(s, c, dil, norm=True):
        super().__init__(); h = max(4, c // 8)
        s.conv1 = nn.Conv1d(c, h, 3, dilation=dil, padding=dil); s.norm1 = nn.GroupNorm(1, h) if norm else nn.Identity()
        s.conv2 = nn.Conv1d(h, 2 * c, 1); s.norm2 = nn.GroupNorm(1, 2 * c) if norm else nn.Identity()
        s.scale = nn.Parameter(torch.full((c,), 1e-3))
    def forward(s, x):
        h = F.glu(s.norm2(s.conv2(F.gelu(s.norm1(s.conv1(x))))), 1)
        return x + s.scale.view(1, -1, 1) * h

class DConv(nn.Module):  # "full" = 2 sub-blocks (dilation 1, 2); "d1" = 1 sub-block; "fold" = no GroupNorm; "d1_fold" = both
    def __init__(s, c, mode):
        super().__init__(); n = 1 if mode in ("d1", "d1_fold") else 2
        s.layers = nn.ModuleList([DConvBlock(c, 2**d, norm=mode not in ("fold", "d1_fold")) for d in range(n)])
    def forward(s, x):  # x: [B, C, F, T]; convolves along time, per frequency row
        B, C, Fr, T = x.shape; y = x.permute(0, 2, 1, 3).reshape(B * Fr, C, T)
        for l in s.layers: y = l(y)
        return y.view(B, Fr, C, T).permute(0, 2, 1, 3)

class Enc(nn.Module):
    def __init__(s, cin, c, mode):
        super().__init__()
        s.conv = nn.Conv2d(cin, c, (8, 1), (4, 1), (2, 0))
        s.dconv = DConv(c, mode) if mode != "none" else None
        s.rewrite = nn.Conv2d(c, 2 * c, 1)
    def forward(s, x):
        y = F.gelu(s.conv(x))
        if s.dconv is not None: y = s.dconv(y)
        return F.glu(s.rewrite(y), 1)

class Dec(nn.Module):
    def __init__(s, cin, cout, last, mode):
        super().__init__(); s.last = last
        s.rewrite = nn.Conv2d(cin, 2 * cin, 3, 1, 1)
        s.dconv = DConv(cin, mode) if mode != "none" else None
        s.conv_tr = nn.ConvTranspose2d(cin, cout, (8, 1), (4, 1))
    def forward(s, x, skip):
        y = F.glu(s.rewrite(x + skip), 1)
        if s.dconv is not None: y = s.dconv(y)
        z = s.conv_tr(y)[..., 2:-2, :]
        return z if s.last else F.gelu(z)

class Attn(nn.Module):  # HTDemucs cross-transformer layer, used as self-attention
    def __init__(s, d, heads, hid):
        super().__init__(); s.H = heads
        s.norm1 = nn.LayerNorm(d); s.in_proj_weight = nn.Parameter(torch.randn(3 * d, d) * d**-0.5)
        s.in_proj_bias = nn.Parameter(torch.zeros(3 * d)); s.out_proj = nn.Linear(d, d)
        s.gamma_1 = nn.Parameter(torch.full((d,), 1e-4)); s.norm2 = nn.LayerNorm(d)
        s.linear1 = nn.Linear(d, hid); s.linear2 = nn.Linear(hid, d)
        s.gamma_2 = nn.Parameter(torch.full((d,), 1e-4)); s.norm_out = nn.GroupNorm(1, d)
    def forward(s, x):
        B, S, C = x.shape
        q, k, v = F.linear(s.norm1(x), s.in_proj_weight, s.in_proj_bias).view(B, S, 3, s.H, C // s.H).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v).permute(0, 2, 1, 3).reshape(B, S, C)
        x = x + s.gamma_1 * s.out_proj(a)
        x = x + s.gamma_2 * s.linear2(F.gelu(s.linear1(s.norm2(x))))
        return s.norm_out(x.transpose(1, 2)).transpose(1, 2)

def sin_emb_2d(d, h, w):
    pe = torch.zeros(d, h, w); half = d // 2
    div = torch.exp(torch.arange(0.0, half, 2) * -(math.log(10000.0) / half))
    pw = torch.arange(0.0, w).unsqueeze(1); ph = torch.arange(0.0, h).unsqueeze(1)
    pe[0:half:2] = torch.sin(pw * div).T.unsqueeze(1).repeat(1, h, 1)
    pe[1:half:2] = torch.cos(pw * div).T.unsqueeze(1).repeat(1, h, 1)
    pe[half::2] = torch.sin(ph * div).T.unsqueeze(2).repeat(1, 1, w)
    pe[half + 1::2] = torch.cos(ph * div).T.unsqueeze(2).repeat(1, 1, w)
    return pe.unsqueeze(0)

class HTDStudent(nn.Module):
    """Spectral-only, vocals-only HTDemucs. Waveform [B, 2, 343040] (7.78 s @ 44.1 kHz) -> vocals [B, 2, 343040]."""
    def __init__(s, dim_f, chs, enc, dec, tpool, bot_dim, ffn, heads, n_layers=3, dim_t=336):
        super().__init__(); s.dim_f, s.dim_t, s.tpool, s.chs = dim_f, dim_t, tpool, list(chs)
        ins = [4] + s.chs[:-1]
        # enc / dec: DConv mode per level, level 0 (full resolution) first
        s.encoder = nn.ModuleList([Enc(ins[i], s.chs[i], enc[i]) for i in range(4)])
        s.decoder = nn.ModuleList([Dec(s.chs[3 - j], ins[3 - j], j == 3, dec[3 - j]) for j in range(4)])
        s.freq_emb = nn.Parameter(torch.zeros(1, s.chs[0], dim_f // 4, 1))
        s.up_proj = nn.Linear(s.chs[-1], bot_dim); s.down_proj = nn.Linear(bot_dim, s.chs[-1])
        s.norm_in = nn.LayerNorm(bot_dim)
        s.bot_layers = nn.ModuleList([Attn(bot_dim, heads, ffn) for _ in range(n_layers)])
        fr = dim_f // 256; pe = sin_emb_2d(bot_dim, fr, dim_t)
        pe = pe.view(1, bot_dim, fr, dim_t // tpool, tpool).mean(-1)
        s.register_buffer("pe2", pe.permute(0, 3, 2, 1).reshape(1, -1, bot_dim))
        s.register_buffer("win", torch.hann_window(4096), persistent=False)

    def core(s, x):  # [B, 4, dim_f, 336] (L re, L im, R re, R im) -> same
        B = x.shape[0]; x = x / 64
        mean = x.mean((1, 2, 3), keepdim=True); std = (x - mean).pow(2).mean((1, 2, 3), keepdim=True).add(1e-12).sqrt()
        h = (x - mean) / (std + 1e-5); skips = []
        for i, e in enumerate(s.encoder):
            h = e(h)
            if i == 0: h = h + s.freq_emb.to(h.dtype)
            skips.append(h)
        _, C, Fr, T = h.shape; Tp = T // s.tpool
        tok = h.reshape(B * C * Fr, Tp, s.tpool).mean(-1).reshape(B, C, Fr, Tp).permute(0, 3, 2, 1).reshape(B, Tp * Fr, C)
        tok = s.norm_in(s.up_proj(tok)) + s.pe2.to(tok.dtype)
        for l in s.bot_layers: tok = l(tok)
        h = s.down_proj(tok).view(B, Tp, Fr, C).permute(0, 3, 2, 1)
        h = h.reshape(B * C * Fr, Tp, 1).expand(-1, -1, s.tpool).reshape(B, C, Fr, T)
        for d in s.decoder: h = d(h, skips.pop())
        return (h * std + mean) * 64

    def stft(s, wav):  # keep eager under torch.compile
        B, S, L = wav.shape
        z = torch.stft(wav.float().reshape(B * S, L), 4096, 1024, window=s.win, center=True, return_complex=True)
        z = z[:, :s.dim_f].view(B, S, s.dim_f, -1)
        return torch.stack([z.real, z.imag], 2).reshape(B, 4, s.dim_f, -1)

    def istft(s, spec, L):
        B = spec.shape[0]; y = spec.float().view(B, 2, 2, s.dim_f, -1)
        c = F.pad(torch.complex(y[:, :, 0], y[:, :, 1]), (0, 0, 0, 2049 - s.dim_f))
        return torch.istft(c.reshape(B * 2, 2049, -1), 4096, 1024, window=s.win, center=True, length=L).view(B, 2, L)

    def forward(s, wav):
        return s.istft(s.core(s.stft(wav)), wav.shape[-1])

C384 = dict(chs=(48, 96, 192, 384), bot_dim=512, heads=8)
OLD = dict(enc=("full",) * 4, dec=("none",) * 4)            # published HTD models: no decoder DConv
D1 = dict(enc=("d1",) * 4, dec=("none",) * 4)
LIVE = dict(enc=("full",) * 4, dec=("full",) * 4)           # v2: DConv everywhere, live GroupNorm
HIRES = dict(enc=("fold", "fold", "full", "full"), dec=("fold", "fold", "full", "full"))  # v2: GN folded on levels 0-1
ALL = dict(enc=("fold",) * 4, dec=("fold",) * 4)            # v2: GN folded everywhere
D1_GN = dict(enc=("d1_fold", "d1_fold", "d1", "d1"), dec=("none",) * 4)  # v2 d1: 1 sub-block, GN folded on levels 0-1
STUDENTS = {  # name: dim_f, DConv modes, tpool, FFN width
    "HTD_16k_HQ":          dict(dim_f=1536, tpool=2, ffn=2048, **OLD, **C384),
    "HTD_11k_HQ":          dict(dim_f=1024, tpool=2, ffn=2048, **OLD, **C384),
    "HTD_11k_Fast":        dict(dim_f=1024, tpool=4, ffn=1024, **OLD, **C384),
    "HTD_8k_Fast":         dict(dim_f=768,  tpool=4, ffn=1024, **OLD, **C384),
    "HTD_8k_d1":           dict(dim_f=768,  tpool=4, ffn=1024, **D1, **C384),
    "HTD_16k_Full":        dict(dim_f=1536, tpool=2, ffn=2048, **LIVE, **C384),
    "HTD_16k_GN":          dict(dim_f=1536, tpool=2, ffn=2048, **HIRES, **C384),
    "HTD_16k_Fast_GN":     dict(dim_f=1536, tpool=4, ffn=1024, **HIRES, **C384),
    "HTD_11k_Full":        dict(dim_f=1024, tpool=2, ffn=2048, **LIVE, **C384),
    "HTD_11k_GN":          dict(dim_f=1024, tpool=2, ffn=2048, **HIRES, **C384),
    "HTD_11k_Fast_GN":     dict(dim_f=1024, tpool=4, ffn=1024, **HIRES, **C384),
    "HTD_11k_Fast_gn_all": dict(dim_f=1024, tpool=4, ffn=1024, **ALL, **C384),
    "HTD_8k_ASR_GN":       dict(dim_f=768,  tpool=4, ffn=1024, **HIRES, **C384),
    "HTD_8k_ASR_gn_all":   dict(dim_f=768,  tpool=4, ffn=1024, **ALL, **C384),
    "HTD_8k_d1_GN":        dict(dim_f=768,  tpool=4, ffn=1024, **D1_GN, **C384),
}
```

Build each with `torch.manual_seed(0); m = HTDStudent(**STUDENTS[name]).cuda().eval()`.

## 3. The reference models

- **HTDemucs**: `demucs.pretrained.get_model("htdemucs")`; if that returns a bag, take `.models[0]` (the single model, all
  4 stems). Time a direct forward call on a `[1, 2, 343980]` (7.80 s) segment, not `apply_model`.
- **Voc_FT_5x and Voc_FT_3x**: download `https://huggingface.co/KTibow/Voc_FT_5x/resolve/main/model_fp16.onnx` and the
  same path under `KTibow/Voc_FT_3x`. They're fp16 ONNX, so convert them to fp32 before `onnx2torch.convert`:

```python
import onnx, numpy as np
from onnx import numpy_helper, TensorProto
m = onnx.load(path)
for i in m.graph.initializer:
    if i.data_type == TensorProto.FLOAT16:
        i.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(i).astype(np.float32), i.name))
for n in m.graph.node:
    if n.op_type == "Cast":
        for a in n.attribute:
            if a.name == "to" and a.i == TensorProto.FLOAT16: a.i = TensorProto.FLOAT
del m.graph.value_info[:]
net = onnx2torch.convert(m).eval()   # input [1, 4, dim_f, 512]: dim_f = 1536 (5x) or 2048 (3x)
```

  Wrap `net` the same way as the students, but with `n_fft=7680`, `hop=1024`, a periodic Hann window, `center=True`,
  `dim_t=512` and chunk = 1024 × 511 = 523264 samples (11.87 s). Keep the lowest `dim_f` bins, use the same 4-channel
  (L re, L im, R re, R im) layout, zero-pad to 3841 bins for the iSTFT, and multiply the output by 1.021.

## 4. Protocol (identical for all 18 models)

- `torch.backends.cudnn.benchmark = True`, batch 1, NCHW. Time end to end on the GPU, from a waveform already on the GPU
  to the vocals waveform on the GPU, including STFT and iSTFT, with `torch.cuda.synchronize()` around each run. Report the
  median of 25 runs after at least 10 warmup runs (more for compiled models, until the timings settle).
- xRT (realtime multiple) = chunk seconds ÷ median seconds. Chunks differ (students 7.78 s, HTDemucs 7.80 s, Voc_FT
  11.87 s), so compare by xRT, never by ms per chunk. Also give xRT at 12.5% and 25% overlap (× 0.875 and × 0.75), and
  "vs HTDemucs" = xRT ÷ HTDemucs's xRT in the same mode.
- Modes:
  1. Eager FP32.
  2. Eager FP16: `torch.autocast("cuda", dtype=torch.float16)` (the T4 has no bf16).
  3. Compiled FP16: the same autocast with `torch.compile(..., mode="reduce-overhead")`, compiling only the network and
     keeping STFT/iSTFT eager. For students and Voc_FT, `m.core = torch.compile(m.core, mode="reduce-overhead")` (or
     the `net` inside the Voc_FT wrapper). For HTDemucs, compile the model and put `torch._dynamo.disable` on its
     `_spec` and `_ispec` methods; otherwise Inductor unrolls the iSTFT window into thousands of kernels. If a compile
     fails, record the error and move on.
  4. ONNX Runtime CUDA FP16 (students, Voc_FT_5x, Voc_FT_3x). Export each student's `core` with `torch.onnx.export`
     (opset 17, input `[1, 4, dim_f, 336]`, `dynamo=False`; if the export rejects
     `F.scaled_dot_product_attention`, swap it for an explicit softmax(QKᵀ/√d)·V only for the export). Convert with
     `onnxconverter_common.float16.convert_float_to_float16(model, keep_io_types=True)`. Run Voc_FT's downloaded
     `model_fp16.onnx` as-is. Time the core alone, using I/O binding on GPU tensors, and the core plus torch GPU
     STFT/iSTFT.

## 5. Deliverables

- `/content/htd_t4_results.json`: environment info, then per model and per mode: median ms, xRT at 0/12.5/25%, vs
  HTDemucs, and any errors.
- `/content/htd_t4.md`, also printed, with these two tables:

| Model | Chunk (s) | Eager FP32 (ms) | Eager FP16 (ms) | Compiled (ms) | Compile speedup | Eager xRT (0%) | Compiled xRT (0%) | Compiled xRT (25%) | Eager vs HTDemucs | Compiled vs HTDemucs |

| Model | ORT core (ms) | ORT end-to-end (ms) | ORT xRT (0%) |

- Two short paragraphs, numbers only and no adjectives: which students beat HTDemucs's xRT in eager and in compiled
  mode, and how each student compares with Voc_FT_5x and Voc_FT_3x on xRT.
