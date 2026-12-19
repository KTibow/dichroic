"""Reusable, low-memory initialization & calibration utilities for HTD v2.

Supports:
  1. Calibrating FixedGroupNorm1 statistics from ANY trained live-GN parent checkpoint on 20 non-eval clips,
     handling both full GN fold (`gn_all`) and partial high-res GN fold (`gn_highres`, L0-1 only).
  2. Importance-slicing width/FFN cuts (e.g., c3=256/D384 or FFN 2x) from either a trained parent checkpoint
     or 04573f0d, with optional low-memory LS refit (`n_cal=1` for K>=1536, `2` for K<=1024).
"""
from __future__ import annotations

import gc
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = "/home/kendell/Code/dichroic"
sys.path.insert(0, ROOT)
from htd.arch import FixedGroupNorm1, HtdConfig, SpectralHTDemucsVoc
from htd.quality_oracle import (
    CLIPS_DIR,
    init_student_sliced,
    ls_refit_student,
    precompute_teacher_calib,
    select_indices,
    wav_to_spec,
)


def _calib_dconv_layer(dconv, x_all: torch.Tensor, label: str, chunk_rows: int = 128) -> torch.Tensor:
    """Forward x_all [N, C, Fr, T] through dconv, calibrating any FixedGroupNorm1 modules in place."""
    if dconv is None:
        return x_all
    B, C, Fr, T = x_all.shape
    h = x_all.permute(0, 2, 1, 3).reshape(B * Fr, C, T)
    for bi, blk in enumerate(dconv.layers):
        if isinstance(blk.norm1, FixedGroupNorm1):
            m1_sum, v1_sum, n1 = 0.0, 0.0, 0
            for s0 in range(0, h.shape[0], chunk_rows):
                z1 = blk.conv1(h[s0 : s0 + chunk_rows])
                m1_sum += float(z1.mean(dim=(1, 2)).sum())
                v1_sum += float(z1.var(dim=(1, 2), unbiased=False).sum())
                n1 += z1.shape[0]
            blk.norm1.fixed_mean.fill_(m1_sum / n1)
            blk.norm1.fixed_var.fill_(v1_sum / n1)

        if isinstance(blk.norm2, FixedGroupNorm1):
            m2_sum, v2_sum, n2 = 0.0, 0.0, 0
            for s0 in range(0, h.shape[0], chunk_rows):
                z1 = blk.conv1(h[s0 : s0 + chunk_rows])
                if blk.norm1 is not None:
                    z1 = blk.norm1(z1)
                a1 = F.relu(z1) if blk.act_name == "relu" else F.gelu(z1)
                z2 = blk.conv2(a1)
                m2_sum += float(z2.mean(dim=(1, 2)).sum())
                v2_sum += float(z2.var(dim=(1, 2), unbiased=False).sum())
                n2 += z2.shape[0]
            blk.norm2.fixed_mean.fill_(m2_sum / n2)
            blk.norm2.fixed_var.fill_(v2_sum / n2)

        outs = []
        for s0 in range(0, h.shape[0], chunk_rows):
            outs.append(blk(h[s0 : s0 + chunk_rows]))
        h = torch.cat(outs, dim=0)
        if isinstance(blk.norm1, FixedGroupNorm1):
            print(
                f"  [CALIB] {label}.b{bi} (FIXED): m1={blk.norm1.fixed_mean.item():+.4f} v1={blk.norm1.fixed_var.item():.4f} | "
                f"m2={blk.norm2.fixed_mean.item():+.4f} v2={blk.norm2.fixed_var.item():.4f}",
                flush=True,
            )
    return h.view(B, Fr, C, T).permute(0, 2, 1, 3)


def calibrate_gn_from_parent(
    parent_pt: str,
    target_cfg: HtdConfig,
    clip_paths: list[str] | None = None,
    batch_size: int = 2,
) -> tuple[SpectralHTDemucsVoc, SpectralHTDemucsVoc]:
    """Load trained live-GN parent, copy weights into target_cfg, calibrate all FixedGroupNorm1 layers on 20 non-eval clips."""
    ck = torch.load(parent_pt, map_location="cpu", weights_only=False)
    parent_cfg = HtdConfig.from_dict(ck["cfg"])
    parent = SpectralHTDemucsVoc(parent_cfg).eval()
    parent.load_state_dict(ck.get("ema", ck.get("model", ck)), strict=True)
    del ck
    gc.collect()

    gn_m = SpectralHTDemucsVoc(target_cfg).eval()
    src_sd = parent.state_dict()
    dst_sd = gn_m.state_dict()
    copied = 0
    for k, v in src_sd.items():
        if k in dst_sd and dst_sd[k].shape == v.shape:
            dst_sd[k].copy_(v)
            copied += 1
    gn_m.load_state_dict(dst_sd, strict=True)
    print(f"[CALIB] Copied {copied}/{len(src_sd)} tensors from {os.path.basename(os.path.dirname(parent_pt))}/{os.path.basename(parent_pt)}", flush=True)

    if clip_paths is None:
        clip_paths = sorted(glob.glob(os.path.join(CLIPS_DIR, "clip_*.npy")))[8:28]
    assert len(clip_paths) == 20, f"Expected 20 calibration clips, got {len(clip_paths)}"

    win = torch.hann_window(4096, periodic=True)
    specs_list = []
    with torch.no_grad():
        for p in clip_paths:
            w = torch.from_numpy(np.load(p)).unsqueeze(0)
            specs_list.append(wav_to_spec(w, target_cfg.dim_f, win))
        specs = torch.cat(specs_list, dim=0)  # [20, 4, K, 336]
        del specs_list

        N = specs.shape[0]
        xd = specs * (1.0 / 64.0)
        mean = xd.mean(dim=(1, 2, 3), keepdim=True)
        std = torch.sqrt((xd - mean).pow(2).mean(dim=(1, 2, 3), keepdim=True) + 1e-12)
        hs = (xd - mean) / (std + 1e-5)
        del specs, xd, mean, std
        gc.collect()

        skips = []
        for i, enc in enumerate(gn_m.encoder):
            outs = [F.gelu(enc.conv(hs[b0 : b0 + batch_size])) for b0 in range(0, N, batch_size)]
            hc = torch.cat(outs, dim=0)
            del hs, outs
            gc.collect()
            hd = _calib_dconv_layer(enc.dconv, hc, f"enc{i}")
            del hc
            gc.collect()
            outs2 = []
            for b0 in range(0, N, batch_size):
                y = F.glu(enc.rewrite(hd[b0 : b0 + batch_size]), dim=1)
                if i == 0:
                    y = y + gn_m.freq_emb
                outs2.append(y)
            hs = torch.cat(outs2, dim=0)
            skips.append(hs)
            del hd, outs2
            gc.collect()

        # Bottleneck
        outs_b = []
        for b0 in range(0, N, batch_size):
            hb = hs[b0 : b0 + batch_size]
            Bb, Cb, Fr, Tb = hb.shape
            if gn_m.tpool > 1:
                Tp = Tb // gn_m.tpool
                hd = hb.reshape(Bb * Cb * Fr, Tp, gn_m.tpool).mean(-1).reshape(Bb, Cb, Fr, Tp)
            else:
                Tp = Tb
                hd = hb
            tok = hd.permute(0, 3, 2, 1).reshape(Bb, Tp * Fr, Cb)
            tok = gn_m.norm_in(gn_m.up_proj(tok)) + gn_m.pe2
            for layer in gn_m.bot_layers:
                tok = layer(tok)
            hb = gn_m.down_proj(tok).view(Bb, Tp, Fr, Cb).permute(0, 3, 2, 1)
            if gn_m.tpool > 1:
                hb = hb.reshape(Bb * Cb * Fr, Tp, 1).expand(Bb * Cb * Fr, Tp, gn_m.tpool).reshape(Bb, Cb, Fr, Tb)
            outs_b.append(hb)
        hs = torch.cat(outs_b, dim=0)
        del outs_b
        gc.collect()

        # Decoder (j=0 -> L3, j=3 -> L0)
        for j, dec in enumerate(gn_m.decoder):
            sk = skips.pop(-1)
            outs = [F.glu(dec.rewrite(hs[b0 : b0 + batch_size] + sk[b0 : b0 + batch_size]), dim=1) for b0 in range(0, N, batch_size)]
            hr = torch.cat(outs, dim=0)
            del hs, sk, outs
            gc.collect()
            hd = _calib_dconv_layer(dec.dconv, hr, f"dec{j}(L{3-j})")
            del hr
            gc.collect()
            outs2 = []
            for b0 in range(0, N, batch_size):
                z = dec.conv_tr(hd[b0 : b0 + batch_size])[..., 2:-2, :]
                if not dec.last:
                    z = F.gelu(z)
                outs2.append(z)
            hs = torch.cat(outs2, dim=0)
            del hd, outs2
            gc.collect()

        del hs
        gc.collect()

    return parent, gn_m


def slice_from_parent(
    parent_pt: str,
    target_cfg: HtdConfig,
    do_ls_refit: bool = True,
) -> tuple[SpectralHTDemucsVoc, SpectralHTDemucsVoc]:
    """Importance-slice a reduced-width/FFN student from a trained live-GN parent checkpoint."""
    ck = torch.load(parent_pt, map_location="cpu", weights_only=False)
    parent_cfg = HtdConfig.from_dict(ck["cfg"])
    parent = SpectralHTDemucsVoc(parent_cfg).eval()
    parent.load_state_dict(ck.get("ema", ck.get("model", ck)), strict=True)
    del ck
    gc.collect()

    clips = sorted(glob.glob(os.path.join(CLIPS_DIR, "clip_*.npy")))
    n_cal = 1 if target_cfg.dim_f >= 1536 else 2
    win = torch.hann_window(4096, periodic=True)
    calib_wavs = torch.stack([torch.from_numpy(np.load(p)) for p in clips[:n_cal]], dim=0)
    L = calib_wavs.shape[-1]
    calib_k = wav_to_spec(calib_wavs, target_cfg.dim_f, win)
    del calib_wavs
    gc.collect()

    enc_e = [torch.zeros(c) for c in parent.chs]
    bot_e = torch.zeros(parent.bot_dim)
    ffn_dim = parent.bot_layers[0].linear1.out_features
    ffn_e = [torch.zeros(ffn_dim) for _ in parent.keep_layers]
    with torch.no_grad():
        xd = calib_k * (1.0 / 64.0)
        mx = xd.mean(dim=(1, 2, 3), keepdim=True)
        sx = torch.sqrt((xd - mx).pow(2).mean(dim=(1, 2, 3), keepdim=True) + 1e-12)
        h = (xd - mx) / (sx + 1e-5)
        for idx_e, enc in enumerate(parent.encoder):
            h = enc(h)
            if idx_e == 0:
                h = h + parent.freq_emb
            enc_e[idx_e] += h.pow(2).mean(dim=(0, 2, 3))
        Bb, Cb, Fr, Tb = h.shape
        Tp = Tb // parent.tpool
        hd = h.reshape(Bb * Cb * Fr, Tp, parent.tpool).mean(-1).reshape(Bb, Cb, Fr, Tp) if parent.tpool > 1 else h
        tok = parent.norm_in(parent.up_proj(hd.permute(0, 3, 2, 1).reshape(Bb, Tp * Fr, Cb))) + parent.pe2
        for li, layer in enumerate(parent.bot_layers):
            bot_e += tok.pow(2).mean(dim=(0, 1))
            ffn_e[li] += F.gelu(layer.linear1(layer.norm2(tok))).pow(2).mean(dim=(0, 1))
            tok = layer(tok)
        bot_e += tok.pow(2).mean(dim=(0, 1))
        del xd, h, hd, tok

    cache_k = {
        "L": L,
        "enc_energy": enc_e,
        "bot_energy": bot_e / (len(parent.keep_layers) + 1),
        "ffn_energy": ffn_e,
    }
    idx = select_indices(parent, target_cfg, cache_k)
    student = init_student_sliced(parent, target_cfg, idx)
    if do_ls_refit:
        tc = precompute_teacher_calib(parent, calib_k)
        ls_refit_student(parent, student, calib_k, idx, t_calib=tc, alpha=0.05)
        del tc
    del calib_k
    gc.collect()
    return parent, student
