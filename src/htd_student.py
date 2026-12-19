"""The Dichroic HTDemucs family: HTDemucs's frequency branch alone (no time branch), vocals only, cut down and
distilled from Voc_FT.

    m = from_onnx("model_fp16.onnx", "HTD_11k_Fast")   # the Hugging Face download, or dist/<name>/model.onnx
    vocals = m(mixture)   # [B, 2, 343040] float32 at 44.1 kHz (7.78 s) -> [B, 2, 343040]

`core` is the part the ONNX / LiteRT files contain: spectrogram [B, 4, dim_f, 336] (left real, left imag, right real,
right imag; STFT n_fft 4096, hop 1024, periodic Hann, centered, lowest dim_f bins) -> the vocals' spectrogram, same
layout. Unlike the Voc_FT family there's no output gain. Parameter names match HTDemucs's where the weights came from.

The first series (HTD_16k_HQ ... HTD_8k_d1) has DConv blocks in the encoder only. v2 also has them in
the decoder (after the rewrite's GLU, before conv_tr), and on some levels their GroupNorms were folded into the convs
("fold": no norm at all). `from_onnx` reads either kind of ONNX file: a deployment export (`src/htd_export.py`: the
fp32 `model.onnx`, or `model_fp16.onnx`, whose weights are upcast to fp32) or the published models' raw training
export (`core.onnx`, `torch.onnx.export` of htd/arch.py's model, which `htd_export.py` takes). Not the `.tflite`.
`src/test_htd_student.py` checks the rebuilt `core` against onnxruntime on each of these files.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class DConvBlock(nn.Module):  # HTDemucs DConv residual sub-block; norm=False: GroupNorm folded into the convs
    def __init__(s, c, dil, norm=True):
        super().__init__(); h = max(4, c // 8)
        s.conv1 = nn.Conv1d(c, h, 3, dilation=dil, padding=dil); s.norm1 = nn.GroupNorm(1, h) if norm else nn.Identity()
        s.conv2 = nn.Conv1d(h, 2 * c, 1); s.norm2 = nn.GroupNorm(1, 2 * c) if norm else nn.Identity()
        s.scale = nn.Parameter(torch.full((c,), 1e-3))
    def forward(s, x):
        h = F.glu(s.norm2(s.conv2(F.gelu(s.norm1(s.conv1(x))))), 1)
        return x + s.scale.view(1, -1, 1) * h

class DConv(nn.Module):  # "full" = 2 sub-blocks (dilation 1, 2); "d1" = 1 sub-block; "fold" = 2 sub-blocks, no GroupNorm
    def __init__(s, c, mode):
        super().__init__(); n = 1 if mode == "d1" else 2
        s.layers = nn.ModuleList([DConvBlock(c, 2**d, norm=mode != "fold") for d in range(n)])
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
        # enc / dec: DConv mode per level ("full", "d1", "fold" or "none"), level 0 (full resolution) first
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
C256 = dict(chs=(48, 96, 192, 256), bot_dim=384, heads=6)
OLD = dict(enc=("full",) * 4, dec=("none",) * 4)            # published HTD models: no decoder DConv
D1 = dict(enc=("d1",) * 4, dec=("none",) * 4)
LIVE = dict(enc=("full",) * 4, dec=("full",) * 4)           # v2: DConv everywhere, live GroupNorm
HIRES = dict(enc=("fold", "fold", "full", "full"), dec=("fold", "fold", "full", "full"))  # v2: GN folded on levels 0-1
ALL = dict(enc=("fold",) * 4, dec=("fold",) * 4)            # v2: GN folded everywhere
STUDENTS = {  # name: dim_f, DConv modes, tpool, FFN width
    "HTD_16k_HQ":          dict(dim_f=1536, tpool=2, ffn=2048, **OLD, **C384),
    "HTD_16k_Fast":        dict(dim_f=1536, tpool=4, ffn=1024, **OLD, **C384),
    "HTD_11k_HQ":          dict(dim_f=1024, tpool=2, ffn=2048, **OLD, **C384),
    "HTD_11k_Fast_v1":     dict(dim_f=1024, tpool=4, ffn=1024, **OLD, **C384),  # trained as HTD_11k_Fast
    "HTD_11k_Compact":     dict(dim_f=1024, tpool=4, ffn=768,  **OLD, **C256),
    "HTD_8k_Fast":         dict(dim_f=768,  tpool=4, ffn=1024, **OLD, **C384),
    "HTD_8k_d1":           dict(dim_f=768,  tpool=4, ffn=1024, **D1, **C384),
    "HTD_8k_Compact":      dict(dim_f=768,  tpool=4, ffn=512,  **D1, chs=(48, 96, 192, 256), bot_dim=256, heads=4),
    "HTD_16k_Full":        dict(dim_f=1536, tpool=2, ffn=2048, **LIVE, **C384),
    "HTD_16k_GN":          dict(dim_f=1536, tpool=2, ffn=2048, **HIRES, **C384),
    "HTD_16k_Fast_GN":     dict(dim_f=1536, tpool=4, ffn=1024, **HIRES, **C384),
    "HTD_11k_Full":        dict(dim_f=1024, tpool=2, ffn=2048, **LIVE, **C384),
    "HTD_11k_GN":          dict(dim_f=1024, tpool=2, ffn=2048, **HIRES, **C384),
    "HTD_11k_Fast_GN":     dict(dim_f=1024, tpool=4, ffn=1024, **HIRES, **C384),
    "HTD_11k_Fast_gn_all": dict(dim_f=1024, tpool=4, ffn=1024, **ALL, **C384),
    "HTD_8k_ASR_GN":       dict(dim_f=768,  tpool=4, ffn=1024, **HIRES, **C384),
    "HTD_8k_ASR_gn_all":   dict(dim_f=768,  tpool=4, ffn=1024, **ALL, **C384),
}
# The v2 models on Hugging Face, by their training names above
STUDENTS.update(HTD_16k=STUDENTS["HTD_16k_Fast_GN"], HTD_11k=STUDENTS["HTD_11k_GN"],
                HTD_11k_Fast=STUDENTS["HTD_11k_Fast_GN"], HTD_8k=STUDENTS["HTD_8k_ASR_GN"])


def from_onnx(path, name):
    """Rebuild a student from an ONNX core: a deployment export (src/htd_export.py; fp32, or fp16 upcast to fp32) or a
    raw training export. Parameters that the exporter left anonymous (transposed Linear weights, and in raw exports
    GroupNorm affines, LayerScale and freq_emb) are named from the node that consumes them."""
    import re

    import onnx
    from onnx import numpy_helper

    m = HTDStudent(**STUDENTS[name]).eval(); sd = m.state_dict()
    g = onnx.load(path).graph
    inits = {i.name: a.astype(np.float32) for i in g.initializer if (a := numpy_helper.to_array(i)).dtype.kind == "f"}
    new, qkv = {}, {}
    def put(k, a):
        assert k in sd and a.size == sd[k].numel() and k not in new, (k, a.shape)
        new[k] = torch.from_numpy(np.ascontiguousarray(a)).reshape(sd[k].shape)
    def scope(n): return n.name.strip("/").rpartition("/")[0].replace("/", ".")
    if not any(k.startswith("m.") for k in inits):  # deployment export: htd_export.py's ExportCore, simplified by onnxsim
        prod = {o: n for n in g.node for o in n.output}
        for node in g.node:
            for x in node.input:
                a = inits.get(x)
                if a is None or a.size == 1 or x == "pe2": continue  # constants, norm pre-scales; pe2 rebuilt
                k = re.sub(r"dconv\.(\d)\.", r"dconv.layers.\1.", x)  # (1, k) 2-D convs, [1, C, 1, 1] affines
                if (r := re.fullmatch(r"(bot_layers\.\d+)\.([qkv])\.bias", x)): qkv[r[1], "bias", "qkv".index(r[2])] = a
                elif k in sd: put(k, a)
                elif node.op_type != "MatMul": raise KeyError(f"unmapped initializer {x} at {node.name}")
                elif (r := re.fullmatch(r"(bot_layers\.\d+)\.([qkv])", scope(node))): qkv[r[1], "weight", "qkv".index(r[2])] = a.T
                elif scope(node): put(scope(node) + ".weight", a.T)
                else:  # Q, K and V projections fused into one MatMul; the layer is that of its input, norm1
                    p = prod[node.input[0]]
                    while p.op_type == "Cast": p = prod[p.input[0]]
                    put(scope(p).rpartition(".")[0] + ".in_proj_weight", a.T)
        for l, w in {k[:2] for k in qkv}: put(f"{l}.in_proj_{w}", np.concatenate([qkv[l, w, i] for i in range(3)]))
    else:  # raw training export (torch.onnx.export of this module, as m.*)
        new = {k: torch.from_numpy(inits["m." + k].copy()).reshape(sd[k].shape) for k in sd if "m." + k in inits}
        for node in g.node:
            for x in node.input:
                if x not in inits or x.startswith("m."): continue
                sc, a = scope(node), inits[x]
                if node.op_type == "MatMul":  # Linear weights, stored transposed
                    k = sc + (".in_proj_weight" if re.fullmatch(r"bot_layers\.\d", sc) else ".weight"); a = a.T
                elif node.op_type == "Mul" and re.fullmatch(r"(encoder|decoder)\.\d\.dconv\.layers\.\d", sc):
                    k = sc + ".scale"
                elif sc.endswith(("norm1", "norm2", "norm_out")):
                    k = sc + (".weight" if node.op_type == "Mul" else ".bias")
                elif sc == "" and node.op_type == "Add":
                    if a.ndim != 4: continue  # pe2: the sinusoidal embedding, rebuilt in __init__
                    k = "freq_emb"
                else: raise KeyError(f"unmapped initializer {x} at {node.name}")
                assert a.size == sd[k].numel(), (k, a.shape, sd[k].shape)
                new[k] = torch.from_numpy(np.array(a)).reshape(sd[k].shape)
    missing = [k for k in sd if k not in new and k != "pe2"]
    assert not missing, missing
    m.load_state_dict(new, strict=False)
    return m
