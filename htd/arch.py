"""Generalized pure-spectral, vocals-only HTDemucs (`SpectralHTDemucsVoc`) for pruning & custom WebGPU/CPU/T4 engines.

Supports full per-level architectural search:
  - dim_f: frequency bins (multiple of 256: 512, 768, 1024, 1280, 1536)
  - chs: per-level channels [c0, c1, c2, c3] (multiples of 16, default [48, 96, 192, 384])
  - dconv_enc / dconv_dec: per-level mode for levels 0..3 (level 0 = full-res, level 3 = bottleneck-res):
      "full"        -> 2 sub-blocks (dil=1,2), live GroupNorm(1)
      "gn_fixed"    -> 2 sub-blocks (dil=1,2), fixed-stat GroupNorm (foldable into conv1/conv2 on export!)
      "d1"          -> 1 sub-block (dil=1), live GroupNorm(1)
      "d1_gn_fixed" -> 1 sub-block (dil=1), fixed-stat GroupNorm
      "none"        -> no DConv at this level
  - dconv_act: "gelu" or "relu"
  - dconv_comp: bottleneck compression ratio (default 8)
  - tpool: temporal pooling factor before bottleneck transformer (1, 2, 4, 8)
  - keep_layers: tuple of kept transformer layers from htdemucs_ft (0..4), or () for no transformer
  - bot_dim: bottleneck transformer dimension (multiple of 64: 256, 384, 512)
  - t_hidden_scale: FFN expansion ratio (e.g. 4.0, 2.0, 1.5, 1.0)
  - t_heads: attention heads (bot_dim // 64)
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def create_2d_sin_embedding(d_model: int, height: int, width: int, max_period: float = 10000.0) -> torch.Tensor:
    assert d_model % 4 == 0
    pe = torch.zeros(d_model, height, width, dtype=torch.float32)
    half = d_model // 2
    div_term = torch.exp(torch.arange(0.0, half, 2, dtype=torch.float32) * -(math.log(max_period) / half))
    pos_w = torch.arange(0.0, width, dtype=torch.float32).unsqueeze(1)
    pos_h = torch.arange(0.0, height, dtype=torch.float32).unsqueeze(1)
    pe[0:half:2, :, :] = torch.sin(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
    pe[1:half:2, :, :] = torch.cos(pos_w * div_term).transpose(0, 1).unsqueeze(1).repeat(1, height, 1)
    pe[half::2, :, :] = torch.sin(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)
    pe[half + 1 :: 2, :, :] = torch.cos(pos_h * div_term).transpose(0, 1).unsqueeze(2).repeat(1, 1, width)
    return pe.unsqueeze(0)


class FixedGroupNorm1(nn.Module):
    """Fixed-statistic GroupNorm(1, C): affine transform with calibrated scalar (mean, std) + per-channel (weight, bias).

    During ONNX export (or after `fold_into_conv()`), folds cleanly into the preceding Conv1d weight & bias,
    eliminating GroupNorm completely from the graph!
    """

    def __init__(self, channels: int, eps: float = 1e-5):
        super().__init__()
        self.channels = channels
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.register_buffer("fixed_mean", torch.tensor(0.0))
        self.register_buffer("fixed_var", torch.tensor(1.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rstd = torch.rsqrt(self.fixed_var + self.eps)
        w = (self.weight * rstd).view(1, -1, 1)
        b = (self.bias - self.fixed_mean * self.weight * rstd).view(1, -1, 1)
        return x * w + b


class DConvSubBlock(nn.Module):
    """One residual block inside HTDemucs DConv."""

    def __init__(
        self,
        channels: int,
        compress: int = 8,
        dilation: int = 1,
        init: float = 1e-3,
        gn_fixed: bool = False,
        act: str = "gelu",
    ):
        super().__init__()
        self.gn_fixed = gn_fixed
        self.act_name = act
        hidden = max(4, channels // compress)
        self.conv1 = nn.Conv1d(channels, hidden, kernel_size=3, dilation=dilation, padding=dilation)
        self.norm1: nn.Module | None = FixedGroupNorm1(hidden) if gn_fixed else nn.GroupNorm(1, hidden)
        self.conv2 = nn.Conv1d(hidden, 2 * channels, kernel_size=1)
        self.norm2: nn.Module | None = FixedGroupNorm1(2 * channels) if gn_fixed else nn.GroupNorm(1, 2 * channels)
        self.scale = nn.Parameter(torch.full((channels,), init))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)
        if self.norm1 is not None:
            h = self.norm1(h)
        h = F.relu(h) if self.act_name == "relu" else F.gelu(h)
        h = self.conv2(h)
        if self.norm2 is not None:
            h = self.norm2(h)
        h = F.glu(h, dim=1)
        return x + self.scale.view(1, -1, 1) * h

    def fold_fixed_gn_(self):
        """Fold FixedGroupNorm1 into conv1/conv2 in-place so ONNX export has zero norm nodes."""
        if not self.gn_fixed:
            return
        with torch.no_grad():
            for conv, attr in ((self.conv1, "norm1"), (self.conv2, "norm2")):
                n = getattr(self, attr)
                if isinstance(n, FixedGroupNorm1):
                    rstd = torch.rsqrt(n.fixed_var + n.eps)
                    w = n.weight * rstd
                    b = n.bias - n.fixed_mean * w
                    conv.weight.mul_(w.view(-1, 1, 1))
                    conv.bias.mul_(w).add_(b)
                    setattr(self, attr, None)


class DConv(nn.Module):
    def __init__(
        self,
        channels: int,
        compress: int = 8,
        mode: str = "full",
        act: str = "gelu",
        init: float = 1e-3,
    ):
        super().__init__()
        self.mode = mode
        depth = 1 if mode in ("d1", "d1_gn_fixed") else 2
        gn_fixed = mode in ("gn_fixed", "d1_gn_fixed")
        self.layers = nn.ModuleList(
            [
                DConvSubBlock(channels, compress=compress, dilation=2**d, init=init, gn_fixed=gn_fixed, act=act)
                for d in range(depth)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class FreqEncLayer(nn.Module):
    def __init__(self, chin: int, ch_inner: int, chout: int | None = None, dconv_mode: str = "full", dconv_comp: int = 8, dconv_act: str = "gelu"):
        super().__init__()
        if chout is None:
            chout = ch_inner
        self.conv = nn.Conv2d(chin, ch_inner, kernel_size=(8, 1), stride=(4, 1), padding=(2, 0))
        self.dconv = DConv(ch_inner, compress=dconv_comp, mode=dconv_mode, act=dconv_act) if dconv_mode != "none" else None
        self.rewrite = nn.Conv2d(ch_inner, 2 * chout, kernel_size=(1, 1), stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.gelu(self.conv(x))
        if self.dconv is not None:
            B, C, Fr, T = y.shape
            yd = self.dconv(y.permute(0, 2, 1, 3).reshape(B * Fr, C, T))
            y = yd.view(B, Fr, C, T).permute(0, 2, 1, 3)
        return F.glu(self.rewrite(y), dim=1)


class FreqDecLayer(nn.Module):
    def __init__(
        self,
        chin: int,
        chout: int,
        ch_inner: int | None = None,
        last: bool = False,
        dconv_mode: str = "full",
        dconv_comp: int = 8,
        dconv_act: str = "gelu",
        rw_k: int = 3,
    ):
        super().__init__()
        if ch_inner is None:
            ch_inner = chin
        self.last = last
        self.rw_k = rw_k
        pad = rw_k // 2
        self.rewrite = nn.Conv2d(chin, 2 * ch_inner, kernel_size=(rw_k, rw_k), stride=1, padding=(pad, pad))
        self.dconv = DConv(ch_inner, compress=dconv_comp, mode=dconv_mode, act=dconv_act) if dconv_mode != "none" else None
        self.conv_tr = nn.ConvTranspose2d(ch_inner, chout, kernel_size=(8, 1), stride=(4, 1), padding=0)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        y = F.glu(self.rewrite(x + skip), dim=1)
        if self.dconv is not None:
            B, C, Fr, T = y.shape
            yd = self.dconv(y.permute(0, 2, 1, 3).reshape(B * Fr, C, T))
            y = yd.view(B, Fr, C, T).permute(0, 2, 1, 3)
        z = self.conv_tr(y)[..., 2:-2, :]
        if not self.last:
            z = F.gelu(z)
        return z


class CleanHtdSelfAttnLayer(nn.Module):
    def __init__(self, dim: int = 512, num_heads: int = 8, hidden_dim: int = 2048):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.dim_head = dim // num_heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.in_proj_weight = nn.Parameter(torch.empty(3 * dim, dim))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * dim))
        self.out_proj = nn.Linear(dim, dim, bias=True)
        self.gamma_1 = nn.Parameter(torch.full((dim,), 1e-4))
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.linear1 = nn.Linear(dim, hidden_dim, bias=True)
        self.linear2 = nn.Linear(hidden_dim, dim, bias=True)
        self.gamma_2 = nn.Parameter(torch.full((dim,), 1e-4))
        self.norm_out = nn.GroupNorm(1, dim, eps=1e-5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, C = x.shape
        H, dh = self.num_heads, self.dim_head
        h1 = self.norm1(x)
        qkv = F.linear(h1, self.in_proj_weight, self.in_proj_bias)
        q, k, v = qkv.view(B, S, 3, H, dh).permute(2, 0, 3, 1, 4)
        if torch.onnx.is_in_onnx_export():
            sc = torch.matmul(q * (dh**-0.5), k.transpose(-2, -1))
            a = torch.matmul(torch.softmax(sc, dim=-1), v)
        else:
            a = F.scaled_dot_product_attention(q, k, v)
        a = a.permute(0, 2, 1, 3).reshape(B, S, C)
        x = x + self.gamma_1 * self.out_proj(a)
        h2 = self.norm2(x)
        x = x + self.gamma_2 * self.linear2(F.gelu(self.linear1(h2)))
        return self.norm_out(x.transpose(1, 2)).transpose(1, 2)


@dataclass
class HtdConfig:
    dim_f: int = 1024
    dim_t: int = 336
    chs: tuple[int, int, int, int] = (48, 96, 192, 384)  # skip highway widths [c0, c1, c2, c3]
    chs_enc: tuple[int, int, int, int] | None = None     # optional decoupled encoder inner widths
    chs_dec: tuple[int, int, int, int] | None = None     # optional decoupled decoder inner widths
    dconv_enc: tuple[str, str, str, str] = ("full", "full", "full", "full")
    dconv_dec: tuple[str, str, str, str] = ("full", "full", "full", "full")  # indexed by level 0..3 (0=full-res)
    dec_rw_k: tuple[int, int, int, int] = (3, 3, 3, 3)  # decoder rewrite kernel size per level 0..3 (3 or 1)
    dconv_act: str = "gelu"
    dconv_comp: int = 8
    tpool: int = 2
    keep_layers: tuple[int, ...] = (0, 2, 4)
    bot_dim: int = 512
    t_hidden_scale: float = 4.0
    t_heads: int = 8

    def enc_chs(self) -> tuple[int, int, int, int]:
        return self.chs_enc if self.chs_enc is not None else self.chs

    def dec_chs(self) -> tuple[int, int, int, int]:
        return self.chs_dec if self.chs_dec is not None else self.chs

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("chs", "chs_enc", "chs_dec", "dconv_enc", "dconv_dec", "dec_rw_k", "keep_layers"):
            if d[k] is not None:
                d[k] = list(d[k])
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "HtdConfig":
        kw = dict(d)
        for k in ("chs", "chs_enc", "chs_dec", "dconv_enc", "dconv_dec", "dec_rw_k", "keep_layers"):
            if k in kw and isinstance(kw[k], list):
                kw[k] = tuple(kw[k])
        return cls(**kw)


def load_htdemucs_state(ckpt_path: str) -> dict[str, torch.Tensor]:
    """Load state_dict from an HTDemucs .th checkpoint without requiring `demucs` to be installed."""
    import pickle

    class _StubUnpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module.startswith("demucs"):
                return type(name, (), {})
            return super().find_class(module, name)

    class _StubPickle:
        Unpickler = _StubUnpickler
        load = staticmethod(lambda f, **kw: _StubUnpickler(f).load())

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False, pickle_module=_StubPickle)
    return ck.get("state", ck.get("state_dict", ck))


class SpectralHTDemucsVoc(nn.Module):
    def __init__(self, cfg: HtdConfig | None = None, **kwargs):
        super().__init__()
        if cfg is None:
            cfg = HtdConfig.from_dict(kwargs) if kwargs else HtdConfig()
        self.cfg = cfg
        self.n_fft = 4096
        self.hop = 1024
        self.dim_f = cfg.dim_f
        self.dim_t = cfg.dim_t
        self.chunk = self.hop * (self.dim_t - 1)
        self.tpool = cfg.tpool
        self.keep_layers = tuple(cfg.keep_layers)
        self.chs = list(cfg.chs)
        self.bot_dim = int(cfg.bot_dim)
        assert self.dim_f % 256 == 0, f"dim_f ({self.dim_f}) must be divisible by 256"
        assert self.dim_t % self.tpool == 0, f"dim_t ({self.dim_t}) must be divisible by tpool ({self.tpool})"

        self.register_buffer("stft_window", torch.hann_window(self.n_fft, periodic=True), persistent=False)

        in_chs = [4] + self.chs[:-1]
        out_chs = self.chs
        enc_in_chs = list(cfg.enc_chs())
        dec_in_chs = list(cfg.dec_chs())
        self.encoder = nn.ModuleList(
            [
                FreqEncLayer(
                    in_chs[i],
                    enc_in_chs[i],
                    out_chs[i],
                    dconv_mode=cfg.dconv_enc[i],
                    dconv_comp=cfg.dconv_comp,
                    dconv_act=cfg.dconv_act,
                )
                for i in range(4)
            ]
        )
        # Decoder in reverse level order: dec[0]=level 3 (c3->c2), ..., dec[3]=level 0 (c0->4)
        self.decoder = nn.ModuleList(
            [
                FreqDecLayer(
                    out_chs[3 - j],
                    in_chs[3 - j] if j < 3 else 4,
                    ch_inner=dec_in_chs[3 - j],
                    last=(j == 3),
                    dconv_mode=cfg.dconv_dec[3 - j],
                    dconv_comp=cfg.dconv_comp,
                    dconv_act=cfg.dconv_act,
                    rw_k=cfg.dec_rw_k[3 - j],
                )
                for j in range(4)
            ]
        )

        self.freq_emb = nn.Parameter(torch.zeros(1, self.chs[0], self.dim_f // 4, 1))

        if len(self.keep_layers) > 0:
            self.up_proj = nn.Linear(self.chs[-1], self.bot_dim)
            self.down_proj = nn.Linear(self.bot_dim, self.chs[-1])
            self.norm_in = nn.LayerNorm(self.bot_dim, eps=1e-5)
            hidden_dim = int(round(self.bot_dim * cfg.t_hidden_scale / 64)) * 64
            self.bot_layers = nn.ModuleList(
                [CleanHtdSelfAttnLayer(self.bot_dim, cfg.t_heads, hidden_dim) for _ in self.keep_layers]
            )
            fr_bot = self.dim_f // 256
            pe = create_2d_sin_embedding(self.bot_dim, fr_bot, self.dim_t)
            if self.tpool > 1:
                pe = pe.view(1, self.bot_dim, fr_bot, self.dim_t // self.tpool, self.tpool).mean(-1)
            pe = pe.permute(0, 3, 2, 1).reshape(1, (self.dim_t // self.tpool) * fr_bot, self.bot_dim)
            self.register_buffer("pe2", pe)

    def core(self, x: torch.Tensor) -> torch.Tensor:
        B, C, Fq, T = x.shape
        x_d = x * (1.0 / 64.0)
        mean = x_d.mean(dim=(1, 2, 3), keepdim=True)
        var = (x_d - mean).pow(2).mean(dim=(1, 2, 3), keepdim=True)
        std = torch.sqrt(var + 1e-12)
        h = (x_d - mean) / (std + 1e-5)

        skips = []
        for idx, enc in enumerate(self.encoder):
            h = enc(h)
            if idx == 0:
                h = h + self.freq_emb.to(h.dtype)
            skips.append(h)

        if len(self.keep_layers) > 0:
            _, Cb, Fr, Tb = h.shape
            if self.tpool > 1:
                Tp = Tb // self.tpool
                hd = h.reshape(B * Cb * Fr, Tp, self.tpool).mean(-1).reshape(B, Cb, Fr, Tp)
            else:
                Tp = Tb
                hd = h
            tok = hd.permute(0, 3, 2, 1).reshape(B, Tp * Fr, Cb)
            tok = self.norm_in(self.up_proj(tok)) + self.pe2.to(tok.dtype)
            for layer in self.bot_layers:
                tok = layer(tok)
            hb = self.down_proj(tok).view(B, Tp, Fr, Cb).permute(0, 3, 2, 1)
            if self.tpool > 1:
                hb = hb.reshape(B * Cb * Fr, Tp, 1).expand(B * Cb * Fr, Tp, self.tpool).reshape(B, Cb, Fr, Tb)
            h = hb
        else:
            h = torch.zeros_like(h)

        for dec in self.decoder:
            h = dec(h, skips.pop(-1))

        return (h * std + mean) * 64.0

    def forward(self, raw_audio: torch.Tensor) -> torch.Tensor:
        B, S, L = raw_audio.shape
        with torch.amp.autocast(raw_audio.device.type, enabled=False):
            win = self.stft_window.to(raw_audio.device)
            z = torch.stft(raw_audio.float().reshape(B * S, L), self.n_fft, self.hop, window=win, center=True, return_complex=True)
            zf = z[:, : self.dim_f, :].view(B, S, self.dim_f, -1)
            spec = torch.stack([zf.real, zf.imag], dim=2).reshape(B, 4, self.dim_f, zf.shape[-1])
        out = self.core(spec).float()
        with torch.amp.autocast(raw_audio.device.type, enabled=False):
            yf = out.view(B, 2, 2, self.dim_f, -1)
            c = torch.complex(yf[:, :, 0], yf[:, :, 1])
            if self.dim_f < (self.n_fft // 2 + 1):
                c = F.pad(c, (0, 0, 0, (self.n_fft // 2 + 1) - self.dim_f))
            wav = torch.istft(c.reshape(B * 2, self.n_fft // 2 + 1, -1), self.n_fft, self.hop, window=win, center=True, length=L)
            return wav.view(B, 2, L)

    def fold_all_fixed_gn_(self):
        for enc in self.encoder:
            if enc.dconv is not None:
                for blk in enc.dconv.layers:
                    blk.fold_fixed_gn_()
        for dec in self.decoder:
            if dec.dconv is not None:
                for blk in dec.dconv.layers:
                    blk.fold_fixed_gn_()

    def load_from_htdemucs_ckpt(self, ckpt_path: str):
        """Loads weights from MIT `04573f0d-f3cf25b2.th` (`htdemucs_ft` vocals) or `955717e8-8726e21a.th`."""
        sd = load_htdemucs_state(ckpt_path)
        assert self.chs == [48, 96, 192, 384] and self.bot_dim == 512, "Use prune/slice loader for reduced widths"
        with torch.no_grad():
            for i in range(4):
                ep = f"encoder.{i}"
                self.encoder[i].conv.weight.copy_(sd[f"{ep}.conv.weight"])
                self.encoder[i].conv.bias.copy_(sd[f"{ep}.conv.bias"])
                self.encoder[i].rewrite.weight.copy_(sd[f"{ep}.rewrite.weight"])
                self.encoder[i].rewrite.bias.copy_(sd[f"{ep}.rewrite.bias"])
                if self.encoder[i].dconv is not None:
                    for d_i, blk in enumerate(self.encoder[i].dconv.layers):
                        dp = f"{ep}.dconv.layers.{d_i}"
                        blk.conv1.weight.copy_(sd[f"{dp}.0.weight"])
                        blk.conv1.bias.copy_(sd[f"{dp}.0.bias"])
                        if blk.norm1 is not None:
                            blk.norm1.weight.copy_(sd[f"{dp}.1.weight"])
                            blk.norm1.bias.copy_(sd[f"{dp}.1.bias"])
                        blk.conv2.weight.copy_(sd[f"{dp}.3.weight"])
                        blk.conv2.bias.copy_(sd[f"{dp}.3.bias"])
                        if blk.norm2 is not None:
                            blk.norm2.weight.copy_(sd[f"{dp}.4.weight"])
                            blk.norm2.bias.copy_(sd[f"{dp}.4.bias"])
                        blk.scale.copy_(sd[f"{dp}.6.scale"])

            emb = sd["freq_emb.embedding.weight"] * 10.0 * 0.2  # [512, 48]
            fr0 = self.dim_f // 4
            self.freq_emb.copy_(emb[:fr0].t().view(1, self.chs[0], fr0, 1))

            if len(self.keep_layers) > 0:
                self.up_proj.weight.copy_(sd["channel_upsampler.weight"][:, :, 0])
                self.up_proj.bias.copy_(sd["channel_upsampler.bias"])
                self.down_proj.weight.copy_(sd["channel_downsampler.weight"][:, :, 0])
                self.down_proj.bias.copy_(sd["channel_downsampler.bias"])
                self.norm_in.weight.copy_(sd["crosstransformer.norm_in.weight"])
                self.norm_in.bias.copy_(sd["crosstransformer.norm_in.bias"])
                for out_idx, src_idx in enumerate(self.keep_layers):
                    lp = f"crosstransformer.layers.{src_idx}"
                    bl = self.bot_layers[out_idx]
                    bl.norm1.weight.copy_(sd[f"{lp}.norm1.weight"])
                    bl.norm1.bias.copy_(sd[f"{lp}.norm1.bias"])
                    bl.in_proj_weight.copy_(sd[f"{lp}.self_attn.in_proj_weight"])
                    bl.in_proj_bias.copy_(sd[f"{lp}.self_attn.in_proj_bias"])
                    bl.out_proj.weight.copy_(sd[f"{lp}.self_attn.out_proj.weight"])
                    bl.out_proj.bias.copy_(sd[f"{lp}.self_attn.out_proj.bias"])
                    bl.gamma_1.copy_(sd[f"{lp}.gamma_1.scale"])
                    bl.norm2.weight.copy_(sd[f"{lp}.norm2.weight"])
                    bl.norm2.bias.copy_(sd[f"{lp}.norm2.bias"])
                    bl.linear1.weight.copy_(sd[f"{lp}.linear1.weight"])
                    bl.linear1.bias.copy_(sd[f"{lp}.linear1.bias"])
                    bl.linear2.weight.copy_(sd[f"{lp}.linear2.weight"])
                    bl.linear2.bias.copy_(sd[f"{lp}.linear2.bias"])
                    bl.gamma_2.copy_(sd[f"{lp}.gamma_2.scale"])
                    bl.norm_out.weight.copy_(sd[f"{lp}.norm_out.weight"])
                    bl.norm_out.bias.copy_(sd[f"{lp}.norm_out.bias"])

            for j in range(4):
                dp = f"decoder.{j}"
                self.decoder[j].rewrite.weight.copy_(sd[f"{dp}.rewrite.weight"])
                self.decoder[j].rewrite.bias.copy_(sd[f"{dp}.rewrite.bias"])
                if self.decoder[j].dconv is not None:
                    for d_i, blk in enumerate(self.decoder[j].dconv.layers):
                        p = f"{dp}.dconv.layers.{d_i}"
                        blk.conv1.weight.copy_(sd[f"{p}.0.weight"])
                        blk.conv1.bias.copy_(sd[f"{p}.0.bias"])
                        if blk.norm1 is not None:
                            blk.norm1.weight.copy_(sd[f"{p}.1.weight"])
                            blk.norm1.bias.copy_(sd[f"{p}.1.bias"])
                        blk.conv2.weight.copy_(sd[f"{p}.3.weight"])
                        blk.conv2.bias.copy_(sd[f"{p}.3.bias"])
                        if blk.norm2 is not None:
                            blk.norm2.weight.copy_(sd[f"{p}.4.weight"])
                            blk.norm2.bias.copy_(sd[f"{p}.4.bias"])
                        blk.scale.copy_(sd[f"{p}.6.scale"])
                w_tr = sd[f"{dp}.conv_tr.weight"]
                b_tr = sd[f"{dp}.conv_tr.bias"]
                if j == 3:
                    w_tr = w_tr[:, 12:16]
                    b_tr = b_tr[12:16]
                self.decoder[j].conv_tr.weight.copy_(w_tr)
                self.decoder[j].conv_tr.bias.copy_(b_tr)


class ONNXHtdVocWrapper(nn.Module):
    def __init__(self, m: SpectralHTDemucsVoc):
        super().__init__()
        self.m = m

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.m.core(x)


def export_onnx(model: SpectralHTDemucsVoc, out_path: str, fold_gn: bool = True):
    import copy

    m = copy.deepcopy(model).cpu().eval()
    if fold_gn:
        m.fold_all_fixed_gn_()
    wrap = ONNXHtdVocWrapper(m)
    dummy = torch.randn(1, 4, m.dim_f, m.dim_t)
    torch.onnx.export(
        wrap,
        dummy,
        out_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
