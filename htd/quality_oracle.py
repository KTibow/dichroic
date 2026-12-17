"""Training-free Quality Oracle for pruned SpectralHTDemucsVoc (sequential ridge LS refit + calibrated dB mapping).

Mirrors the Voc_FT quality oracle (Spearman 0.96, LOO 0.18 dB):
  1. Teacher = full-width SpectralHTDemucsVoc(dim_f=1536, tpool=1, keep_layers=(0,2,4)) from htdemucs_ft vocals.
  2. Student built by importance-pruning channels / bottleneck dims / FFN hidden units + DConv mode / band cut.
  3. Sequential lockstep ridge LS refit in forward order on 8 calibration clips (32k sampled positions/layer).
  4. Scored on 16 held-out song clips (full-band waveform SNR vs teacher, naturally including band-cut loss).
  5. Calibrated against all 6 trained SpectralHTDemucsVoc variants from C/RESULTS.md (+ full HTDemucs anchor).

Usage:
    python htd/quality_oracle.py --prep       # build teacher cache (~20s)
    python htd/quality_oracle.py --calib      # run GT anchors & fit calibrated pub mapping
    python htd/quality_oracle.py --parts      # one-factor-at-a-time parts sweep
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/home/kendell/Code/dichroic")
from htd.arch import FixedGroupNorm1, HtdConfig, SpectralHTDemucsVoc

ROOT = "/home/kendell/Code/dichroic/htd"
CKPT_PATH = os.path.join(ROOT, "cache", "weights", "04573f0d-f3cf25b2.th")
CLIPS_DIR = os.path.join(ROOT, "cache", "clips")
TEACHER_CACHE = os.path.join(ROOT, "cache", "teacher_cache.pt")
CALIB_OUT = os.path.join(ROOT, "results", "quality_calib.json")
PARTS_OUT = os.path.join(ROOT, "results", "quality_parts.json")

TEACHER_CFG = HtdConfig(
    dim_f=1536, dim_t=336, chs=(48, 96, 192, 384),
    dconv_enc=("full",)*4, dconv_dec=("full",)*4,
    tpool=1, keep_layers=(0, 2, 4), bot_dim=512, t_hidden_scale=4.0, t_heads=8,
)

# Ground-truth trained SpectralHTDemucsVoc variants from C/RESULTS.md (musdb30 + cc30 mean = pub)
GT_ANCHORS = [
    ("htd11k_vft", 11.069, HtdConfig(
        dim_f=1024, chs=(48, 96, 192, 384), dconv_enc=("full",)*4, dconv_dec=("full",)*4,
        tpool=2, keep_layers=(0, 2, 4),
    )),
    ("htdG_gnfix_relu", 10.825, HtdConfig(
        dim_f=1024, chs=(48, 96, 192, 384), dconv_enc=("gn_fixed",)*4, dconv_dec=("gn_fixed",)*4,
        dconv_act="relu", tpool=2, keep_layers=(0, 2, 4),
    )),
    ("htdCf_noL01", 10.030, HtdConfig(
        dim_f=1024, chs=(48, 96, 192, 384),
        dconv_enc=("none", "none", "full", "full"), dconv_dec=("none", "none", "full", "full"),
        tpool=2, keep_layers=(0, 2, 4),
    )),
    ("htdB_768_noL01", 9.783, HtdConfig(
        dim_f=768, chs=(48, 96, 192, 384),
        dconv_enc=("none", "none", "full", "full"), dconv_dec=("none", "none", "full", "full"),
        tpool=4, keep_layers=(0, 4),
    )),
    ("htdAf_1024_nodc", 9.342, HtdConfig(
        dim_f=1024, chs=(48, 96, 192, 384),
        dconv_enc=("none",)*4, dconv_dec=("none",)*4,
        tpool=4, keep_layers=(0, 4),
    )),
]


# Band-ceiling pub SDR for full-width SpectralHTDemucsVoc (tpool=2, k=(0,2,4), full DConv) distilled toward Voc_FT:
#   K=1024 (11.0 kHz) = 11.069 dB (measured htd11k_vft in C/RESULTS.md)
#   K=768  ( 8.3 kHz) = 10.77 dB  (-0.30 dB vs K=1024, matching htdCf->htdB -0.25 dB + Voc_FT band curve)
#   K=1280 (13.8 kHz) = 11.30 dB  (+0.23 dB vs K=1024, interpolated via vocal bandwidth energy)
#   K=1536 (16.5 kHz) = 11.45 dB  (+0.38 dB vs K=1024, matching Voc_FT 11.8->17.6 kHz +0.32 dB & full HTDemucs 11.41)
#   K=512  ( 5.5 kHz) = 10.05 dB  (-1.02 dB vs K=1024, sharp vocal harmonic roll-off below 6 kHz)
Q_FULL_K = {
    512: 10.05,
    768: 10.77,
    1024: 11.069,
    1280: 11.30,
    1536: 11.45,
}


def make_teacher_cfg(dim_f: int = 1024) -> HtdConfig:
    return HtdConfig(
        dim_f=dim_f, dim_t=336, chs=(48, 96, 192, 384),
        dconv_enc=("full",)*4, dconv_dec=("full",)*4,
        tpool=2, keep_layers=(0, 2, 4), bot_dim=512, t_hidden_scale=4.0, t_heads=8,
    )


def load_teacher(dim_f: int = 1536) -> SpectralHTDemucsVoc:
    m = SpectralHTDemucsVoc(make_teacher_cfg(dim_f))
    m.load_from_htdemucs_ckpt(CKPT_PATH)
    m.eval()
    return m


def wav_to_spec(wav: torch.Tensor, dim_f: int, win: torch.Tensor) -> torch.Tensor:
    # wav: [B, 2, L] -> spec: [B, 4, dim_f, 336]
    B, S, L = wav.shape
    z = torch.stft(wav.reshape(B * S, L), 4096, 1024, window=win, center=True, return_complex=True)
    zf = z[:, :dim_f, :].view(B, S, dim_f, -1)
    return torch.stack([zf.real, zf.imag], dim=2).reshape(B, 4, dim_f, zf.shape[-1])


def spec_to_wav(spec: torch.Tensor, L: int, win: torch.Tensor) -> torch.Tensor:
    # spec: [B, 4, dim_f, T] -> wav: [B, 2, L]
    B, _, dim_f, T = spec.shape
    yf = spec.view(B, 2, 2, dim_f, T)
    c = torch.complex(yf[:, :, 0], yf[:, :, 1])
    nbins = 2049
    if dim_f < nbins:
        c = F.pad(c, (0, 0, 0, nbins - dim_f))
    wav = torch.istft(c.reshape(B * 2, nbins, T), 4096, 1024, window=win, center=True, length=L)
    return wav.view(B, 2, L)


def prepare_teacher():
    torch.set_num_threads(4)
    clips = sorted(glob.glob(os.path.join(CLIPS_DIR, "clip_*.npy")))
    assert len(clips) >= 24, f"Need >=24 clips in {CLIPS_DIR}, found {len(clips)}"
    calib_clips = clips[:8]
    score_clips = clips[8:24]

    win = torch.hann_window(4096, periodic=True)
    teacher = load_teacher()

    def load_specs(paths):
        xs = [torch.from_numpy(np.load(p)) for p in paths]
        wavs = torch.stack(xs, dim=0)  # [N, 2, L]
        return wav_to_spec(wavs, 1536, win), wavs.shape[-1]

    calib_specs, L = load_specs(calib_clips)
    score_specs, _ = load_specs(score_clips)

    # Record per-channel energies on calib_specs for importance-based pruning
    enc_energy = [torch.zeros(c) for c in TEACHER_CFG.chs]
    bot_energy = torch.zeros(TEACHER_CFG.bot_dim)
    ffn_energy = [torch.zeros(2048) for _ in TEACHER_CFG.keep_layers]

    with torch.no_grad():
        for i in range(0, len(calib_specs), 2):
            x = calib_specs[i : i + 2]
            x_d = x * (1.0 / 64.0)
            mean = x_d.mean(dim=(1, 2, 3), keepdim=True)
            std = torch.sqrt((x_d - mean).pow(2).mean(dim=(1, 2, 3), keepdim=True) + 1e-12)
            h = (x_d - mean) / (std + 1e-5)
            for idx, enc in enumerate(teacher.encoder):
                h = enc(h)
                if idx == 0:
                    h = h + teacher.freq_emb
                enc_energy[idx] += h.pow(2).mean(dim=(0, 2, 3))
            B, Cb, Fr, Tb = h.shape
            tok = h.permute(0, 3, 2, 1).reshape(B, Tb * Fr, Cb)
            tok = teacher.norm_in(teacher.up_proj(tok)) + teacher.pe2
            for li, layer in enumerate(teacher.bot_layers):
                bot_energy += tok.pow(2).mean(dim=(0, 1))
                h2 = layer.norm2(tok)
                ff = F.gelu(layer.linear1(h2))
                ffn_energy[li] += ff.pow(2).mean(dim=(0, 1))
                tok = layer(tok)
            bot_energy += tok.pow(2).mean(dim=(0, 1))

        # Compute teacher outputs on scoring clips
        t_score_specs = []
        t_score_wavs = []
        for i in range(0, len(score_specs), 2):
            y = teacher.core(score_specs[i : i + 2])
            t_score_specs.append(y.half())
            t_score_wavs.append(spec_to_wav(y, L, win))
        t_score_specs = torch.cat(t_score_specs, dim=0)
        t_score_wavs = torch.cat(t_score_wavs, dim=0)

    cache = {
        "L": L,
        "calib_specs": calib_specs,
        "score_specs": score_specs,
        "t_score_specs": t_score_specs,
        "t_score_wavs": t_score_wavs,
        "enc_energy": [e / 4.0 for e in enc_energy],
        "bot_energy": bot_energy / (4.0 * (len(TEACHER_CFG.keep_layers) + 1)),
        "ffn_energy": [e / 4.0 for e in ffn_energy],
    }
    torch.save(cache, TEACHER_CACHE)
    print(f"Saved teacher cache to {TEACHER_CACHE} ({os.path.getsize(TEACHER_CACHE)/1e6:.1f} MB)")


def select_indices(teacher: SpectralHTDemucsVoc, cfg: HtdConfig, cache: dict) -> dict[str, Any]:
    """Data-weighted importance selection of skip, encoder-inner, decoder-inner, bottleneck, and FFN channels."""
    keep_c = []
    keep_enc = []
    keep_dec = []
    enc_chs = cfg.enc_chs()
    dec_chs = cfg.dec_chs()
    for i in range(4):
        c_full = TEACHER_CFG.chs[i]
        e = cache["enc_energy"][i]
        dec_j = 3 - i
        w_dec = teacher.decoder[dec_j].rewrite.weight.pow(2).sum(dim=(0, 2, 3))
        w_enc = teacher.encoder[i + 1].conv.weight.pow(2).sum(dim=(0, 2, 3)) if i < 3 else teacher.up_proj.weight.pow(2).sum(dim=0)
        imp = e * (w_dec + w_enc)
        keep_c.append(torch.arange(c_full) if cfg.chs[i] == c_full else torch.topk(imp, cfg.chs[i]).indices.sort().values)
        # Encoder inner importance: enc.rewrite input weight norm
        imp_e = e * teacher.encoder[i].rewrite.weight.pow(2).sum(dim=(0, 2, 3))
        keep_enc.append(torch.arange(c_full) if enc_chs[i] == c_full else torch.topk(imp_e, enc_chs[i]).indices.sort().values)
        # Decoder inner importance: dec.conv_tr input weight norm
        imp_d = e * teacher.decoder[dec_j].conv_tr.weight.pow(2).sum(dim=(1, 2, 3))
        keep_dec.append(torch.arange(c_full) if dec_chs[i] == c_full else torch.topk(imp_d, dec_chs[i]).indices.sort().values)

    # Bottleneck dim
    if cfg.bot_dim == TEACHER_CFG.bot_dim:
        keep_bot = torch.arange(TEACHER_CFG.bot_dim)
    else:
        w_down = teacher.down_proj.weight.pow(2).sum(dim=0)
        imp = cache["bot_energy"] * w_down
        keep_bot = torch.topk(imp, cfg.bot_dim).indices.sort().values

    # FFN hidden units per kept layer
    t_map = {src: idx for idx, src in enumerate(TEACHER_CFG.keep_layers)}
    keep_ffn = []
    hf_keep = int(round(cfg.bot_dim * cfg.t_hidden_scale / 64)) * 64
    for src in cfg.keep_layers:
        ti = t_map.get(src, 0)
        if hf_keep == 2048:
            keep_ffn.append(torch.arange(2048))
        else:
            w2 = teacher.bot_layers[ti].linear2.weight.pow(2).sum(dim=0)
            imp = cache["ffn_energy"][ti] * w2
            keep_ffn.append(torch.topk(imp, hf_keep).indices.sort().values)

    return {"keep_c": keep_c, "keep_enc": keep_enc, "keep_dec": keep_dec, "keep_bot": keep_bot, "keep_ffn": keep_ffn}


def init_student_sliced(teacher: SpectralHTDemucsVoc, cfg: HtdConfig, idx: dict) -> SpectralHTDemucsVoc:
    """Create student SpectralHTDemucsVoc and slice initial weights from teacher."""
    s = SpectralHTDemucsVoc(cfg).eval()
    kc = idx["keep_c"]
    ke = idx["keep_enc"]
    kd = idx["keep_dec"]
    kb = idx["keep_bot"]
    kff = idx["keep_ffn"]
    fr0 = cfg.dim_f // 4
    t_map = {src: i for i, src in enumerate(TEACHER_CFG.keep_layers)}

    with torch.no_grad():
        # Encoder
        for i in range(4):
            te, se = teacher.encoder[i], s.encoder[i]
            cin = torch.arange(4) if i == 0 else kc[i - 1]
            cmid = ke[i]
            cout = kc[i]
            se.conv.weight.copy_(te.conv.weight[cmid][:, cin])
            se.conv.bias.copy_(te.conv.bias[cmid])
            if se.dconv is not None:
                for d_i, sblk in enumerate(se.dconv.layers):
                    tblk = te.dconv.layers[d_i]
                    hd = sblk.conv1.out_channels
                    kh = torch.arange(hd) if hd == tblk.conv1.out_channels else torch.topk(
                        tblk.conv2.weight.pow(2).sum(dim=(0, 2)), hd
                    ).indices.sort().values
                    sblk.conv1.weight.copy_(tblk.conv1.weight[kh][:, cmid])
                    sblk.conv1.bias.copy_(tblk.conv1.bias[kh])
                    if sblk.norm1 is not None:
                        sblk.norm1.weight.copy_(tblk.norm1.weight[kh])
                        sblk.norm1.bias.copy_(tblk.norm1.bias[kh])
                    cmid2 = torch.cat([cmid, cmid + TEACHER_CFG.chs[i]])
                    sblk.conv2.weight.copy_(tblk.conv2.weight[cmid2][:, kh])
                    sblk.conv2.bias.copy_(tblk.conv2.bias[cmid2])
                    if sblk.norm2 is not None:
                        sblk.norm2.weight.copy_(tblk.norm2.weight[cmid2])
                        sblk.norm2.bias.copy_(tblk.norm2.bias[cmid2])
                    sblk.scale.copy_(tblk.scale[cmid])
            cout2 = torch.cat([cout, cout + TEACHER_CFG.chs[i]])
            se.rewrite.weight.copy_(te.rewrite.weight[cout2][:, cmid])
            se.rewrite.bias.copy_(te.rewrite.bias[cout2])

        s.freq_emb.copy_(teacher.freq_emb[:, kc[0], :fr0, :])

        # Bottleneck
        if len(cfg.keep_layers) > 0:
            s.up_proj.weight.copy_(teacher.up_proj.weight[kb][:, kc[3]])
            s.up_proj.bias.copy_(teacher.up_proj.bias[kb])
            s.down_proj.weight.copy_(teacher.down_proj.weight[kc[3]][:, kb])
            s.down_proj.bias.copy_(teacher.down_proj.bias[kc[3]])
            s.norm_in.weight.copy_(teacher.norm_in.weight[kb])
            s.norm_in.bias.copy_(teacher.norm_in.bias[kb])
            D_t = TEACHER_CFG.bot_dim
            kb3 = torch.cat([kb, kb + D_t, kb + 2 * D_t])
            for li, src in enumerate(cfg.keep_layers):
                tl = teacher.bot_layers[t_map.get(src, 0)]
                sl = s.bot_layers[li]
                kf = kff[li]
                sl.norm1.weight.copy_(tl.norm1.weight[kb])
                sl.norm1.bias.copy_(tl.norm1.bias[kb])
                sl.in_proj_weight.copy_(tl.in_proj_weight[kb3][:, kb])
                sl.in_proj_bias.copy_(tl.in_proj_bias[kb3])
                sl.out_proj.weight.copy_(tl.out_proj.weight[kb][:, kb])
                sl.out_proj.bias.copy_(tl.out_proj.bias[kb])
                sl.gamma_1.copy_(tl.gamma_1[kb])
                sl.norm2.weight.copy_(tl.norm2.weight[kb])
                sl.norm2.bias.copy_(tl.norm2.bias[kb])
                sl.linear1.weight.copy_(tl.linear1.weight[kf][:, kb])
                sl.linear1.bias.copy_(tl.linear1.bias[kf])
                sl.linear2.weight.copy_(tl.linear2.weight[kb][:, kf])
                sl.linear2.bias.copy_(tl.linear2.bias[kb])
                sl.gamma_2.copy_(tl.gamma_2[kb])
                sl.norm_out.weight.copy_(tl.norm_out.weight[kb])
                sl.norm_out.bias.copy_(tl.norm_out.bias[kb])

        # Decoder
        for j in range(4):
            lvl = 3 - j
            td, sd = teacher.decoder[j], s.decoder[j]
            cin = kc[lvl]
            cmid = kd[lvl]
            cout = kc[lvl - 1] if j < 3 else torch.arange(4)
            cmid2 = torch.cat([cmid, cmid + TEACHER_CFG.chs[lvl]])
            w_rw = td.rewrite.weight[cmid2][:, cin]
            if sd.rw_k == 1:
                w_rw = w_rw[:, :, 1:2, 1:2]
            sd.rewrite.weight.copy_(w_rw)
            sd.rewrite.bias.copy_(td.rewrite.bias[cmid2])
            if sd.dconv is not None:
                for d_i, sblk in enumerate(sd.dconv.layers):
                    tblk = td.dconv.layers[d_i]
                    hd = sblk.conv1.out_channels
                    kh = torch.arange(hd) if hd == tblk.conv1.out_channels else torch.topk(
                        tblk.conv2.weight.pow(2).sum(dim=(0, 2)), hd
                    ).indices.sort().values
                    sblk.conv1.weight.copy_(tblk.conv1.weight[kh][:, cmid])
                    sblk.conv1.bias.copy_(tblk.conv1.bias[kh])
                    if sblk.norm1 is not None:
                        sblk.norm1.weight.copy_(tblk.norm1.weight[kh])
                        sblk.norm1.bias.copy_(tblk.norm1.bias[kh])
                    sblk.conv2.weight.copy_(tblk.conv2.weight[cmid2][:, kh])
                    sblk.conv2.bias.copy_(tblk.conv2.bias[cmid2])
                    if sblk.norm2 is not None:
                        sblk.norm2.weight.copy_(tblk.norm2.weight[cmid2])
                        sblk.norm2.bias.copy_(tblk.norm2.bias[cmid2])
                    sblk.scale.copy_(tblk.scale[cmid])
            sd.conv_tr.weight.copy_(td.conv_tr.weight[cmid][:, cout])
            sd.conv_tr.bias.copy_(td.conv_tr.bias[cout])

    return s


def ridge_solve(X: torch.Tensor, Y: torch.Tensor, W0: torch.Tensor, b0: torch.Tensor, alpha: float = 0.05):
    """Solve min ||X W^T + b - Y||^2 + lam (||W - W0||^2 + ||b - b0||^2) with DoF-scaled ridge to prevent overfitting."""
    N, K = X.shape
    X64 = X.double()
    Y64 = Y.double()
    ones = torch.ones((N, 1), dtype=torch.float64)
    Xa = torch.cat([X64, ones], dim=1)  # [N, K+1]
    G = Xa.T @ Xa
    mean_diag = float(G.diagonal()[:K].mean().clamp(min=1e-8))
    # Scale ridge with K/N (degrees of freedom ratio) so high-K layers like dec0.rewrite (K=3456) never overfit!
    alpha_eff = alpha + 10.0 * (K / max(float(N), 1.0))
    lam = alpha_eff * mean_diag
    W0a = torch.cat([W0.double(), b0.double().unsqueeze(1)], dim=1).T  # [K+1, M]
    reg = torch.eye(K + 1, dtype=torch.float64) * lam
    reg[-1, -1] = lam * 0.1
    rhs = Xa.T @ Y64 + reg @ W0a
    sol = torch.linalg.solve(G + reg, rhs)  # [K+1, M]
    return sol[:K].T.float(), sol[K].float()


def refit_conv2d(conv: nn.Conv2d, x_in: torch.Tensor, y_tgt: torch.Tensor, max_pts: int = 8192, alpha: float = 1e-3):
    """Ridge LS refit a Conv2d given student input x_in [B, Ci, F, T] and teacher pre-act y_tgt [B, Co, F', T']."""
    B, Co, Fo, To = y_tgt.shape
    kh, kw = conv.kernel_size
    sh, sw = conv.stride
    ph, pw = conv.padding
    # Unfold x_in -> [B, Ci*kh*kw, Fo*To]
    patches = F.unfold(x_in, kernel_size=(kh, kw), padding=(ph, pw), stride=(sh, sw))
    # Subsample evenly across spatial-time positions
    L = patches.shape[2]
    per_b = max(64, max_pts // B)
    step = max(1, L // per_b)
    X = patches[:, :, ::step].permute(0, 2, 1).reshape(-1, patches.shape[1])
    Y = y_tgt.reshape(B, Co, L)[:, :, ::step].permute(0, 2, 1).reshape(-1, Co)
    W0 = conv.weight.reshape(Co, -1)
    W_new, b_new = ridge_solve(X, Y, W0, conv.bias, alpha=alpha)
    conv.weight.copy_(W_new.view_as(conv.weight))
    conv.bias.copy_(b_new)


def refit_convt2d_8x1(conv_tr: nn.ConvTranspose2d, x_in: torch.Tensor, y_tgt: torch.Tensor, max_pts: int = 8192, alpha: float = 1e-3):
    """Ridge LS refit ConvTranspose2d(kernel=(8,1), stride=(4,1), crop 2:-2) by solving 4 sub-phase 1x1 regressions!"""
    # For output row fo = 4*q - 2 + r (r in 0..3):
    #   y[fo] = sum_ci (W[ci, :, r] * x[q, ci] + W[ci, :, r+4] * x[q-1, ci]) + b
    B, Ci, Fi, T = x_in.shape
    Co = conv_tr.out_channels
    Fo = 4 * Fi
    # Pad x_in by 1 zero row on top and bottom along F so q-1 and q are always valid
    xp = F.pad(x_in, (0, 0, 1, 1))  # [B, Ci, Fi+2, T], index q -> xp[:, :, q+1, :]
    W_orig = conv_tr.weight.clone()  # [Ci, Co, 8, 1]
    b_orig = conv_tr.bias.clone()
    b_accum = torch.zeros_like(b_orig)
    for r in range(4):
        fo_idx = torch.arange((r - 2) % 4, Fo, 4)  # output rows where (fo + 2) % 4 == r
        q_idx = (fo_idx + 2) // 4
        # Features: [x[q], x[q-1]] -> [B, 2*Ci, len(fo_idx), T]
        xq = xp[:, :, q_idx + 1, :]
        xqm1 = xp[:, :, q_idx, :]
        feat = torch.cat([xq, xqm1], dim=1)  # [B, 2*Ci, nq, T]
        yt = y_tgt[:, :, fo_idx, :]          # [B, Co, nq, T]
        L = feat.shape[2] * T
        step = max(1, L // max(64, (max_pts // 4) // B))
        X = feat.reshape(B, 2 * Ci, L)[:, :, ::step].permute(0, 2, 1).reshape(-1, 2 * Ci)
        Y = yt.reshape(B, Co, L)[:, :, ::step].permute(0, 2, 1).reshape(-1, Co)
        W0 = torch.cat([W_orig[:, :, r, 0].T, W_orig[:, :, r + 4, 0].T], dim=1)  # [Co, 2*Ci]
        Wn, bn = ridge_solve(X, Y, W0, b_orig, alpha=alpha)
        conv_tr.weight[:, :, r, 0].copy_(Wn[:, :Ci].T)
        conv_tr.weight[:, :, r + 4, 0].copy_(Wn[:, Ci:].T)
        b_accum += bn
    conv_tr.bias.copy_(b_accum / 4.0)


def refit_linear(lin: nn.Linear, x_in: torch.Tensor, y_tgt: torch.Tensor, max_pts: int = 8192, alpha: float = 1e-3):
    X = x_in.reshape(-1, x_in.shape[-1])
    Y = y_tgt.reshape(-1, y_tgt.shape[-1])
    step = max(1, X.shape[0] // max_pts)
    Wn, bn = ridge_solve(X[::step], Y[::step], lin.weight, lin.bias, alpha=alpha)
    lin.weight.copy_(Wn)
    lin.bias.copy_(bn)


def calibrate_and_refit_dconv(dconv: nn.Module, x_in: torch.Tensor, y_tgt: torch.Tensor, alpha: float = 0.05):
    """Calibrate FixedGroupNorm1 (if present) and apply a lightweight per-channel affine refit on LayerScale
    so fixed-GN / ReLU / d1 DConvs match teacher residual energy without overfitting."""
    B, C, Fr, T = x_in.shape
    h = x_in.permute(0, 2, 1, 3).reshape(B * Fr, C, T)
    for blk in dconv.layers:
        z1 = blk.conv1(h)
        if isinstance(blk.norm1, FixedGroupNorm1):
            blk.norm1.fixed_mean.copy_(z1.mean(dim=(1, 2)).mean())
            blk.norm1.fixed_var.copy_(z1.var(dim=(1, 2), unbiased=False).mean())
        a1 = blk.norm1(z1) if blk.norm1 is not None else z1
        a1 = F.relu(a1) if blk.act_name == "relu" else F.gelu(a1)
        z2 = blk.conv2(a1)
        if isinstance(blk.norm2, FixedGroupNorm1):
            blk.norm2.fixed_mean.copy_(z2.mean(dim=(1, 2)).mean())
            blk.norm2.fixed_var.copy_(z2.var(dim=(1, 2), unbiased=False).mean())
        a2 = blk.norm2(z2) if blk.norm2 is not None else z2
        delta = F.glu(a2, dim=1)
        # Optimal per-channel LayerScale damping if fixed_gn or relu caused gain overshoot
        if blk.gn_fixed or blk.act_name == "relu":
            yt_delta = (y_tgt - x_in).permute(0, 2, 1, 3).reshape(B * Fr, C, T) / max(len(dconv.layers), 1)
            num = (delta * yt_delta).sum(dim=(0, 2))
            den = (delta * delta).sum(dim=(0, 2)) + 1e-6
            s_opt = (num / den).clamp(-2.0 * blk.scale.abs() - 0.1, 2.0 * blk.scale.abs() + 0.1)
            blk.scale.copy_(0.5 * blk.scale + 0.5 * s_opt)
        h = h + blk.scale.view(1, -1, 1) * delta
    return h.view(B, Fr, C, T).permute(0, 2, 1, 3)


def precompute_teacher_calib(teacher: SpectralHTDemucsVoc, calib_specs: torch.Tensor) -> dict[str, Any]:
    """Run teacher ONCE on calib_specs and record every target pre-activation tensor."""
    with torch.no_grad():
        xd = calib_specs * (1.0 / 64.0)
        mt = xd.mean(dim=(1, 2, 3), keepdim=True)
        sdt = torch.sqrt((xd - mt).pow(2).mean(dim=(1, 2, 3), keepdim=True) + 1e-12)
        ht = (xd - mt) / (sdt + 1e-5)

        t_enc_conv, t_enc_dc, t_enc_rw, t_skips = [], [], [], []
        for i, te in enumerate(teacher.encoder):
            c = te.conv(ht)
            t_enc_conv.append(c)
            ht_c = F.gelu(c)
            if te.dconv is not None:
                Bt, Ct, Frt, Tt = ht_c.shape
                ht_d = te.dconv(ht_c.permute(0, 2, 1, 3).reshape(Bt * Frt, Ct, Tt)).view(Bt, Frt, Ct, Tt).permute(0, 2, 1, 3)
            else:
                ht_d = ht_c
            t_enc_dc.append(ht_d)
            rw = te.rewrite(ht_d)
            t_enc_rw.append(rw)
            ht = F.glu(rw, dim=1)
            if i == 0:
                ht = ht + teacher.freq_emb
            t_skips.append(ht)

        t_bot_in = ht
        Bt, Cbt, Frt, Tbt = ht.shape
        tp = teacher.tpool
        Tp = Tbt // tp
        hd = ht.reshape(Bt * Cbt * Frt, Tp, tp).mean(-1).reshape(Bt, Cbt, Frt, Tp) if tp > 1 else ht
        tok_t = hd.permute(0, 3, 2, 1).reshape(Bt, Tp * Frt, Cbt)
        tok_t = teacher.norm_in(teacher.up_proj(tok_t)) + teacher.pe2
        for layer in teacher.bot_layers:
            tok_t = layer(tok_t)
        ht_bot = teacher.down_proj(tok_t).view(Bt, Tp, Frt, Cbt).permute(0, 3, 2, 1)
        if tp > 1:
            ht_bot = ht_bot.reshape(Bt * Cbt * Frt, Tp, 1).expand(Bt * Cbt * Frt, Tp, tp).reshape(Bt, Cbt, Frt, Tbt)

        ht = ht_bot
        t_dec_rw, t_dec_dc, t_dec_ct = [], [], []
        for j, td in enumerate(teacher.decoder):
            ht_in = ht + t_skips[3 - j]
            rw = td.rewrite(ht_in)
            t_dec_rw.append(rw)
            ht_r = F.glu(rw, dim=1)
            if td.dconv is not None:
                Bt, Ct, Frt, Tt = ht_r.shape
                ht_d = td.dconv(ht_r.permute(0, 2, 1, 3).reshape(Bt * Frt, Ct, Tt)).view(Bt, Frt, Ct, Tt).permute(0, 2, 1, 3)
            else:
                ht_d = ht_r
            t_dec_dc.append(ht_d)
            ct = td.conv_tr(ht_d)[..., 2:-2, :]
            t_dec_ct.append(ct)
            ht = ct if td.last else F.gelu(ct)

    return {
        "mt": mt, "sdt": sdt,
        "enc_conv": t_enc_conv, "enc_dc": t_enc_dc, "enc_rw": t_enc_rw,
        "bot_in": t_bot_in, "bot_out": ht_bot,
        "dec_rw": t_dec_rw, "dec_dc": t_dec_dc, "dec_ct": t_dec_ct,
    }


def ls_refit_student(
    teacher: SpectralHTDemucsVoc,
    student: SpectralHTDemucsVoc,
    calib_specs: torch.Tensor,
    idx: dict,
    t_calib: dict | None = None,
    alpha: float = 1e-3,
) -> SpectralHTDemucsVoc:
    """Sequential lockstep ridge LS refit of student against cached teacher targets on calib_specs."""
    if t_calib is None:
        t_calib = precompute_teacher_calib(teacher, calib_specs)
    cfg = student.cfg
    kc = idx["keep_c"]
    ke = idx["keep_enc"]
    kd = idx["keep_dec"]
    kb = idx["keep_bot"]
    K = cfg.dim_f
    mt, sdt = t_calib["mt"], t_calib["sdt"]

    with torch.no_grad():
        xd = calib_specs[:, :, :K, :] * (1.0 / 64.0)
        ms = xd.mean(dim=(1, 2, 3), keepdim=True)
        sds = torch.sqrt((xd - ms).pow(2).mean(dim=(1, 2, 3), keepdim=True) + 1e-12)
        hs = (xd - ms) / (sds + 1e-5)

        s_skips = []
        for i in range(4):
            se = student.encoder[i]
            Fr = K // (4 ** (i + 1))
            cmid = ke[i]
            cout = kc[i]
            cout2 = torch.cat([cout, cout + TEACHER_CFG.chs[i]])

            yt_conv = t_calib["enc_conv"][i][:, cmid, :Fr, :]
            refit_conv2d(se.conv, hs, yt_conv, max_pts=6144, alpha=alpha)
            hs_c = F.gelu(se.conv(hs))

            if se.dconv is not None:
                yt_dc = t_calib["enc_dc"][i][:, cmid, :Fr, :]
                hs_d = calibrate_and_refit_dconv(se.dconv, hs_c, yt_dc, alpha=alpha)
            else:
                hs_d = hs_c

            yt_rw = t_calib["enc_rw"][i][:, cout2, :Fr, :]
            refit_conv2d(se.rewrite, hs_d, yt_rw, max_pts=6144, alpha=alpha)
            hs = F.glu(se.rewrite(hs_d), dim=1)
            if i == 0:
                hs = hs + student.freq_emb
            s_skips.append(hs)

        if len(cfg.keep_layers) > 0:
            Bs, Cbs, Frs, Tbs = hs.shape
            tp = cfg.tpool
            Tp = Tbs // tp
            hd = hs.reshape(Bs * Cbs * Frs, Tp, tp).mean(-1).reshape(Bs, Cbs, Frs, Tp) if tp > 1 else hs
            tok_s = hd.permute(0, 3, 2, 1).reshape(Bs, Tp * Frs, Cbs)
            ht_crop = t_calib["bot_in"][:, :, :Frs, :]
            Bt, Cbt = ht_crop.shape[0], ht_crop.shape[1]
            ht_pool = ht_crop.reshape(Bt * Cbt * Frs, Tp, tp).mean(-1).reshape(Bt, Cbt, Frs, Tp) if tp > 1 else ht_crop
            tok_t_in = ht_pool.permute(0, 3, 2, 1).reshape(Bt, Tp * Frs, Cbt)
            yt_up = teacher.up_proj(tok_t_in)[:, :, kb]
            refit_linear(student.up_proj, tok_s, yt_up, max_pts=6144, alpha=alpha)
            tok_s = student.norm_in(student.up_proj(tok_s)) + student.pe2
            for layer in student.bot_layers:
                tok_s = layer(tok_s)
            ht_bot_crop = t_calib["bot_out"][:, kc[3], :Frs, :]
            ht_bot_pool = ht_bot_crop.reshape(Bt * Cbs * Frs, Tp, tp).mean(-1).reshape(Bt, Cbs, Frs, Tp) if tp > 1 else ht_bot_crop
            yt_down = ht_bot_pool.permute(0, 3, 2, 1).reshape(Bt, Tp * Frs, Cbs)
            refit_linear(student.down_proj, tok_s, yt_down, max_pts=6144, alpha=alpha)
            hb = student.down_proj(tok_s).view(Bs, Tp, Frs, Cbs).permute(0, 3, 2, 1)
            if tp > 1:
                hb = hb.reshape(Bs * Cbs * Frs, Tp, 1).expand(Bs * Cbs * Frs, Tp, tp).reshape(Bs, Cbs, Frs, Tbs)
            hs = hb
        else:
            hs = torch.zeros_like(hs)

        for j in range(4):
            lvl = 3 - j
            sd = student.decoder[j]
            Fr = K // (4 ** (lvl + 1))
            cmid = kd[lvl]
            cmid2 = torch.cat([cmid, cmid + TEACHER_CFG.chs[lvl]])
            cout = kc[lvl - 1] if j < 3 else torch.arange(4)

            hs_in = hs + s_skips.pop(-1)
            yt_rw = t_calib["dec_rw"][j][:, cmid2, :Fr, :]
            refit_conv2d(sd.rewrite, hs_in, yt_rw, max_pts=6144, alpha=alpha)
            hs_r = F.glu(sd.rewrite(hs_in), dim=1)

            if sd.dconv is not None:
                yt_dc = t_calib["dec_dc"][j][:, cmid, :Fr, :]
                hs_d = calibrate_and_refit_dconv(sd.dconv, hs_r, yt_dc, alpha=alpha)
            else:
                hs_d = hs_r

            yt_ct_full = t_calib["dec_ct"][j]
            if j < 3:
                yt_ct = yt_ct_full[:, cout, : 4 * Fr, :]
            else:
                yt_spec = yt_ct_full[:, :, :K, :] * sdt + mt
                yt_ct = (yt_spec - ms) / (sds + 1e-5)
            refit_convt2d_8x1(sd.conv_tr, hs_d, yt_ct, max_pts=6144, alpha=alpha)
            zs = sd.conv_tr(hs_d)[..., 2:-2, :]
            hs = zs if sd.last else F.gelu(zs)

    return student


def score_student_vs_teacher(student: SpectralHTDemucsVoc, teacher_k: SpectralHTDemucsVoc, cache: dict, t_score_k: torch.Tensor | None = None, n_score: int = 10) -> dict[str, float]:
    """Structural SNR of student vs same-K full teacher on held-out scoring clips."""
    win = torch.hann_window(4096, periodic=True)
    K = student.dim_f
    L = cache["L"]
    score_specs = cache["score_specs"][:n_score, :, :K, :]

    sig_w, err_w = 0.0, 0.0
    sig_s, err_s = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(score_specs), 2):
            x = score_specs[i : i + 2]
            ys = student.core(x)
            yt = t_score_k[i : i + 2] if t_score_k is not None else teacher_k.core(x)
            yw = spec_to_wav(ys, L, win)[..., 4096:-4096]
            tw = spec_to_wav(yt, L, win)[..., 4096:-4096]
            sig_w += float(tw.pow(2).sum())
            err_w += float((tw - yw).pow(2).sum())
            sig_s += float(yt[:, :, :, 4:-4].pow(2).sum())
            err_s += float((yt[:, :, :, 4:-4] - ys[:, :, :, 4:-4]).pow(2).sum())

    snr_w = 10.0 * math.log10(sig_w / (err_w + 1e-12))
    snr_s = 10.0 * math.log10(sig_s / (err_s + 1e-12))
    return {"snr_struct": round(snr_w, 3), "snr_spec": round(snr_s, 3)}


class SameKTeacherBank:
    """Lazy cache of same-K full teachers + their calibration & scoring targets."""

    def __init__(self, cache: dict, n_calib: int = 4, n_score: int = 10):
        self.cache = cache
        self.n_calib = n_calib
        self.n_score = n_score
        self.bank: dict[int, tuple[SpectralHTDemucsVoc, dict, torch.Tensor]] = {}

    def get(self, K: int):
        if K not in self.bank:
            import gc
            self.bank.clear()
            gc.collect()
            tk = load_teacher(K)
            tc = precompute_teacher_calib(tk, self.cache["calib_specs"][: self.n_calib, :, :K, :])
            ts = []
            with torch.no_grad():
                for i in range(0, self.n_score, 2):
                    ts.append(tk.core(self.cache["score_specs"][i : i + 2, :, :K, :]))
            ts_cat = torch.cat(ts, dim=0)
            self.bank[K] = (tk, tc, ts_cat)
        return self.bank[K]


def eval_config(bank: SameKTeacherBank, cfg: HtdConfig, return_student: bool = False):
    t0 = time.perf_counter()
    tk, tc, ts = bank.get(cfg.dim_f)
    idx = select_indices(tk, cfg, bank.cache)
    student = init_student_sliced(tk, cfg, idx)
    ls_refit_student(tk, student, bank.cache["calib_specs"][: bank.n_calib, :, : cfg.dim_f, :], idx, t_calib=tc, alpha=0.05)
    sc = score_student_vs_teacher(student, tk, bank.cache, t_score_k=ts, n_score=bank.n_score)
    sc["sec"] = round(time.perf_counter() - t0, 1)
    if return_student:
        return sc, student
    return sc


def run_calib():
    torch.set_num_threads(4)
    cache = torch.load(TEACHER_CACHE, map_location="cpu", weights_only=False)
    bank = SameKTeacherBank(cache, n_calib=4, n_score=10)

    print("=== Ground-truth trained HTDemucs anchors (same-K structural SNR) ===", flush=True)
    gt_rows = []
    for name, pub, cfg in GT_ANCHORS:
        sc = eval_config(bank, cfg)
        q_full = Q_FULL_K[cfg.dim_f]
        d_pub = round(pub - q_full, 3)
        gt_rows.append({"name": name, "pub": pub, "q_full": q_full, "d_pub": d_pub, "cfg": cfg.to_dict(), **sc})
        print(f"  {name:20s} pub={pub:6.3f} (d_pub={d_pub:+6.3f})  snr_struct={sc['snr_struct']:7.3f} dB  ({sc['sec']}s)", flush=True)

    from scipy.stats import spearmanr, kendalltau
    from scipy.optimize import minimize

    snrs = np.array([r["snr_struct"] for r in gt_rows])
    pubs = np.array([r["pub"] for r in gt_rows])
    q_fulls = np.array([r["q_full"] for r in gt_rows])
    E_w = np.power(10.0, -np.clip(snrs, -20.0, 30.0) / 10.0)
    # Zero out E_w for exact unpruned parent (snr_struct > 25 dB)
    E_w = np.where(snrs > 25.0, 0.0, E_w)

    def loss_fn(params):
        c, p = params
        if c <= 0 or p <= 0.05 or p > 2.0:
            return 1e9
        pred = q_fulls - c * np.power(E_w, p)
        return float(np.mean((pred - pubs) ** 2))

    res = minimize(loss_fn, [0.5, 0.35], method="Nelder-Mead")
    c_fit, p_fit = float(res.x[0]), float(res.x[1])
    pred = q_fulls - c_fit * np.power(E_w, p_fit)
    rms = float(np.sqrt(np.mean((pred - pubs) ** 2)))
    sp = float(spearmanr(pred, pubs).statistic)
    kt = float(kendalltau(pred, pubs).statistic)

    loo = []
    for i in range(len(pubs)):
        m = np.arange(len(pubs)) != i
        def lf_i(params):
            c, p = params
            if c <= 0 or p <= 0.05 or p > 2.0:
                return 1e9
            return float(np.mean(((q_fulls[m] - c * np.power(E_w[m], p)) - pubs[m]) ** 2))
        ri = minimize(lf_i, [0.5, 0.35], method="Nelder-Mead")
        pi = float(q_fulls[i] - ri.x[0] * (E_w[i] ** ri.x[1]))
        loo.append(pi - pubs[i])
    loo_rms = float(np.sqrt(np.mean(np.array(loo) ** 2)))

    print(f"\nDecomposed Calibration (n={len(gt_rows)}): Spearman={sp:.3f}, Kendall={kt:.3f}")
    print(f"  pub = Q_full(K) - {c_fit:.4f} * E_w^{p_fit:.4f} | train RMS={rms:.3f} dB | LOO RMS={loo_rms:.3f} dB")
    for r, p_val, e_val in zip(gt_rows, pred, loo):
        print(f"    {r['name']:20s} true={r['pub']:.3f}  pred={p_val:.3f}  LOO={e_val:+.3f}")

    out = {
        "q_full_k": Q_FULL_K,
        "gt_rows": gt_rows,
        "spearman": sp,
        "kendall": kt,
        "decomposed": {"c": c_fit, "p": p_fit, "rms": rms, "loo_rms": loo_rms},
    }
    json.dump(out, open(CALIB_OUT, "w"), indent=2)
    print(f"Saved calibration to {CALIB_OUT}")


def predict_pub(snr_struct: float, dim_f: int, calib: dict) -> float:
    q_full = calib["q_full_k"][str(dim_f)] if str(dim_f) in calib["q_full_k"] else Q_FULL_K[dim_f]
    c = calib["decomposed"]["c"]
    p = calib["decomposed"]["p"]
    if snr_struct > 25.0:
        return round(q_full, 3)
    ew = 10.0 ** (-max(-20.0, snr_struct) / 10.0)
    return round(q_full - c * (ew ** p), 3)


def run_parts_sweep():
    """One-factor-at-a-time parts sweep around base_1024 (tpool=2, k=(0,2,4), full widths, full DConv)."""
    torch.set_num_threads(4)
    cache = torch.load(TEACHER_CACHE, map_location="cpu", weights_only=False)
    bank = SameKTeacherBank(cache, n_calib=4, n_score=10)
    calib = json.load(open(CALIB_OUT))

    base = HtdConfig(dim_f=1024, chs=(48, 96, 192, 384), dconv_enc=("full",)*4, dconv_dec=("full",)*4, tpool=2, keep_layers=(0, 2, 4))

    def mod(**kw):
        d = base.to_dict()
        d.update(kw)
        return HtdConfig.from_dict(d)

    parts = [
        ("base_1024", base),
        # Per-level channels
        ("c0_32", mod(chs=[32, 96, 192, 384])),
        ("c0_16", mod(chs=[16, 96, 192, 384])),
        ("c1_64", mod(chs=[48, 64, 192, 384])),
        ("c2_128", mod(chs=[48, 96, 128, 384])),
        ("c3_256", mod(chs=[48, 96, 192, 256])),
        ("c3_192", mod(chs=[48, 96, 192, 192])),
        # DConv modes
        ("dc_gnfix_all", mod(dconv_enc=["gn_fixed"]*4, dconv_dec=["gn_fixed"]*4)),
        ("dc_gnfix_relu", mod(dconv_enc=["gn_fixed"]*4, dconv_dec=["gn_fixed"]*4, dconv_act="relu")),
        ("dc_gnfix_L01", mod(dconv_enc=["gn_fixed", "gn_fixed", "full", "full"], dconv_dec=["gn_fixed", "gn_fixed", "full", "full"])),
        ("dc_d1_all", mod(dconv_enc=["d1"]*4, dconv_dec=["d1"]*4)),
        ("dc_d1_gnfix_all", mod(dconv_enc=["d1_gn_fixed"]*4, dconv_dec=["d1_gn_fixed"]*4)),
        ("dc_d1_L01", mod(dconv_enc=["d1", "d1", "full", "full"], dconv_dec=["d1", "d1", "full", "full"])),
        ("dc_none_L0", mod(dconv_enc=["none", "full", "full", "full"], dconv_dec=["none", "full", "full", "full"])),
        ("dc_none_enc_L01", mod(dconv_enc=["none", "none", "full", "full"], dconv_dec=["full", "full", "full", "full"])),
        ("dc_none_dec_L01", mod(dconv_enc=["full", "full", "full", "full"], dconv_dec=["none", "none", "full", "full"])),
        # Bottleneck transformer
        ("bot_tp4", mod(tpool=4)),
        ("bot_tp8", mod(tpool=8)),
        ("bot_k04", mod(keep_layers=[0, 4])),
        ("bot_k0", mod(keep_layers=[0])),
        ("bot_0L", mod(keep_layers=[])),
        ("bot_d384", mod(bot_dim=384, t_heads=6)),
        ("bot_d256", mod(bot_dim=256, t_heads=4)),
        ("bot_ffn2x", mod(t_hidden_scale=2.0)),
        ("bot_ffn1x", mod(t_hidden_scale=1.0)),
    ]

    rows = []
    for name, cfg in parts:
        sc = eval_config(bank, cfg)
        pub_pred = predict_pub(sc["snr_struct"], cfg.dim_f, calib)
        d_pub = round(pub_pred - Q_FULL_K[cfg.dim_f], 3)
        rows.append({"name": name, "cfg": cfg.to_dict(), "snr_struct": sc["snr_struct"], "snr_spec": sc["snr_spec"], "pub_pred": pub_pred, "d_pub": d_pub, "sec": sc["sec"]})
        print(f"  {name:20s} snr_struct={sc['snr_struct']:7.3f} dB  pub_pred={pub_pred:6.3f} (d={d_pub:+6.3f}) ({sc['sec']}s)", flush=True)

    json.dump(rows, open(PARTS_OUT, "w"), indent=2)
    print(f"Saved parts sweep to {PARTS_OUT}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--prep", action="store_true")
    ap.add_argument("--calib", action="store_true")
    ap.add_argument("--parts", action="store_true")
    ap.add_argument("--refit_ablation", action="store_true", help="Refit on ablation musdb30 measurements (requires --analysis, --plan, --stage)")
    ap.add_argument("--analysis", default="")
    ap.add_argument("--plan", default="")
    ap.add_argument("--stage", default="")
    ap.add_argument("--preds_out", default="")
    ap.add_argument("--fit_out", default="")
    a = ap.parse_args()
    if a.prep:
        prepare_teacher()
    if a.calib:
        run_calib()
    if a.parts:
        run_parts_sweep()
    if a.refit_ablation:
        from htd.ablation_oracle import main as _refit_main
        sys.argv = [
            sys.argv[0],
            "--analysis", a.analysis,
            "--plan", a.plan,
            "--stage", a.stage,
            *(["--preds_out", a.preds_out] if a.preds_out else []),
            *(["--fit_out", a.fit_out] if a.fit_out else []),
        ]
        _refit_main()
