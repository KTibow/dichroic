"""The Dichroic HTDemucs family: HTDemucs's frequency branch alone (no time branch), vocals only, cut down and
distilled from Voc_FT.

    m = HTDStudent(**STUDENTS["HTD_11k_Fast"]); m.load_state_dict(...)   # or: m = from_onnx("dist/HTD_11k_Fast/model.onnx", "HTD_11k_Fast")
    vocals = m(mixture)   # [B, 2, 343040] float32 at 44.1 kHz (7.78 s) -> [B, 2, 343040]

`core` is the part the ONNX / LiteRT files contain: spectrogram [B, 4, dim_f, 336] (left real, left imag, right real,
right imag; STFT n_fft 4096, hop 1024, periodic Hann, centered, lowest dim_f bins) -> the vocals' spectrogram, same
layout. Unlike the Voc_FT family there's no output gain. Parameter names match HTDemucs's where the weights came from.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class DConvBlock(nn.Module):  # HTDemucs DConv residual sub-block
    def __init__(s, c, dil):
        super().__init__(); h = max(4, c // 8)
        s.conv1 = nn.Conv1d(c, h, 3, dilation=dil, padding=dil); s.norm1 = nn.GroupNorm(1, h)
        s.conv2 = nn.Conv1d(h, 2 * c, 1); s.norm2 = nn.GroupNorm(1, 2 * c)
        s.scale = nn.Parameter(torch.full((c,), 1e-3))
    def forward(s, x):
        h = F.glu(s.norm2(s.conv2(F.gelu(s.norm1(s.conv1(x))))), 1)
        return x + s.scale.view(1, -1, 1) * h

class DConv(nn.Module):  # mode "full" = 2 sub-blocks (dilation 1, 2); "d1" = 1 sub-block
    def __init__(s, c, mode):
        super().__init__(); s.layers = nn.ModuleList([DConvBlock(c, 2**d) for d in range(2 if mode == "full" else 1)])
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

class Dec(nn.Module):  # students have no decoder DConv
    def __init__(s, cin, cout, last):
        super().__init__(); s.last = last
        s.rewrite = nn.Conv2d(cin, 2 * cin, 3, 1, 1); s.conv_tr = nn.ConvTranspose2d(cin, cout, (8, 1), (4, 1))
    def forward(s, x, skip):
        z = s.conv_tr(F.glu(s.rewrite(x + skip), 1))[..., 2:-2, :]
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
    def __init__(s, dim_f, chs, dconv, tpool, bot_dim, ffn, heads, n_layers=3, dim_t=336):
        super().__init__(); s.dim_f, s.dim_t, s.tpool, s.chs = dim_f, dim_t, tpool, list(chs)
        ins = [4] + s.chs[:-1]
        s.encoder = nn.ModuleList([Enc(ins[i], s.chs[i], dconv) for i in range(4)])
        s.decoder = nn.ModuleList([Dec(s.chs[3 - j], ins[3 - j], j == 3) for j in range(4)])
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
STUDENTS = {  # name: (dim_f, dconv, tpool, ffn, widths)
    "HTD_16k_HQ":      dict(dim_f=1536, dconv="full", tpool=2, ffn=2048, **C384),
    "HTD_16k_Fast":    dict(dim_f=1536, dconv="full", tpool=4, ffn=1024, **C384),
    "HTD_11k_HQ":      dict(dim_f=1024, dconv="full", tpool=2, ffn=2048, **C384),
    "HTD_11k_Fast":    dict(dim_f=1024, dconv="full", tpool=4, ffn=1024, **C384),
    "HTD_11k_Compact": dict(dim_f=1024, dconv="full", tpool=4, ffn=768,  **C256),
    "HTD_8k_Fast":     dict(dim_f=768,  dconv="full", tpool=4, ffn=1024, **C384),
    "HTD_8k_d1":       dict(dim_f=768,  dconv="d1",   tpool=4, ffn=1024, **C384),
    "HTD_8k_Compact":  dict(dim_f=768,  dconv="d1",   tpool=4, ffn=512, chs=(48, 96, 192, 256), bot_dim=256, heads=4),
}


def from_onnx(path, name):
    """Rebuild a student from its exported ONNX core. torch.onnx.export folded some parameters (GroupNorm affines,
    LayerScale, freq_emb, transposed Linear weights) into anonymous initializers; each is named back from the node that
    consumes it."""
    import re

    import onnx
    from onnx import numpy_helper

    m = HTDStudent(**STUDENTS[name]).eval()
    g = onnx.load(path).graph
    inits = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    sd = m.state_dict()
    new = {k: torch.from_numpy(inits["m." + k].copy()).reshape(sd[k].shape) for k in sd if "m." + k in inits}
    for node in g.node:
        for x in node.input:
            if x not in inits or x.startswith("m."):
                continue
            scope, op = node.name.rsplit("/", 1)
            scope = scope.strip("/").replace("/", ".")
            a = inits[x]
            if node.op_type == "MatMul":  # Linear weights, stored transposed
                k = scope + (".in_proj_weight" if re.fullmatch(r"bot_layers\.\d+", scope) else ".weight")
                a = a.T
            elif node.op_type == "Mul" and re.fullmatch(r"(encoder|decoder)\.\d\.dconv\.layers\.\d", scope):
                k = scope + ".scale"
            elif scope.endswith(("norm1", "norm2", "norm_out")):
                k = scope + (".weight" if node.op_type == "Mul" else ".bias")
            elif scope == "" and node.op_type == "Add":
                if a.ndim != 4:
                    continue  # pe2: the sinusoidal embedding, rebuilt in __init__
                k = "freq_emb"
            else:
                raise KeyError(f"unmapped initializer {x} at {node.name}")
            assert a.size == sd[k].numel(), (k, a.shape, sd[k].shape)
            new[k] = torch.from_numpy(np.array(a)).reshape(sd[k].shape)
    missing = [k for k in sd if k not in new and k != "pe2"]
    assert not missing, missing
    m.load_state_dict(new, strict=False)
    return m
