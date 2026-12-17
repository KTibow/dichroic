"""Prepare Round 2 ablation plan, init checkpoints (including properly calibrated gn_fixed from trained R1 control,
and importance-sliced FFN 2x from 04573f0d), refit quality_oracle.py on Round 1 measurements, and commit Round 2
pre-training predictions to results/ablation/predictions.jsonl BEFORE renting Round 2.
"""
from __future__ import annotations

import copy
import gc
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.stats import t as student_t

ROOT = "/home/kendell/Code/dichroic"
sys.path.insert(0, ROOT)
from htd.arch import FixedGroupNorm1, HtdConfig, SpectralHTDemucsVoc
from htd.ablation_prep_r1 import make_ctrl
from htd.ablation_train import eval_musdb30_fp32, load_musdb30
from htd.quality_oracle import (
    CKPT_PATH,
    CLIPS_DIR,
    TEACHER_CACHE,
    init_student_sliced,
    load_teacher,
    ls_refit_student,
    precompute_teacher_calib,
    score_student_vs_teacher,
    select_indices,
    spec_to_wav,
    wav_to_spec,
)

ABL = os.path.join(ROOT, "results", "ablation")
INITS_R2 = os.path.join(ABL, "inits_r2")
PLAN_R2 = os.path.join(ABL, "plan_r2.json")
PRED_OUT = os.path.join(ABL, "predictions.jsonl")
R1_ANALYSIS = os.path.join(ABL, "analysis_r1.json")
R1_CTRL_PT = os.path.join(ABL, "runs", "r1_ctrl_s42", "final_ema.pt")
R1_2048_PT = os.path.join(ABL, "runs", "r1_fullband_2048", "final_ema.pt")


def build_ffn2x_init(out_path: str):
    """Direct slice from 04573f0d with importance-selected 1024/2048 FFN hidden units (all other weights exact)."""
    cache = torch.load(TEACHER_CACHE, map_location="cpu", weights_only=False)
    tk = load_teacher(1024)
    cfg = make_ctrl(t_hidden_scale=2.0)
    idx = select_indices(tk, cfg, cache)
    s = init_student_sliced(tk, cfg, idx)
    pm = round(sum(p.numel() for p in s.parameters()) / 1e6, 3)
    torch.save({"cfg": cfg.to_dict(), "model": s.state_dict(), "source": "04573f0d-f3cf25b2.th", "method": "direct_slice_ffn_importance"}, out_path)
    print(f"[INIT] r2_ffn2x params={pm:.3f}M -> {out_path}", flush=True)
    del tk, s, cache
    gc.collect()
    return pm


def build_gn_fixed_init(ctrl_pt: str, out_path: str):
    """Calibrate FixedGroupNorm1 statistics from the TRAINED Round 1 control on 20 held-out clips (NOT musdb30)."""
    ck = torch.load(ctrl_pt, map_location="cpu", weights_only=False)
    ctrl_cfg = HtdConfig.from_dict(ck["cfg"])
    ctrl = SpectralHTDemucsVoc(ctrl_cfg).eval()
    ctrl.load_state_dict(ck["ema"], strict=True)

    gn_cfg = make_ctrl(dconv_enc=("gn_fixed",) * 4, dconv_dec=("gn_fixed",) * 4)
    gn_m = SpectralHTDemucsVoc(gn_cfg).eval()

    # Copy all matching parameters (everything except fixed_mean/fixed_var buffers)
    src_sd = ctrl.state_dict()
    dst_sd = gn_m.state_dict()
    copied = 0
    for k, v in src_sd.items():
        if k in dst_sd and dst_sd[k].shape == v.shape:
            dst_sd[k].copy_(v)
            copied += 1
    gn_m.load_state_dict(dst_sd, strict=True)
    print(f"[INIT] r2_gn_fixed copied {copied}/{len(src_sd)} tensors from trained R1 control", flush=True)

    # Calibrate FixedGroupNorm1 sequentially on 20 held-out clips (clip_08..27.npy)
    clip_paths = sorted(glob.glob(os.path.join(CLIPS_DIR, "clip_*.npy")))[8:28]
    win = torch.hann_window(4096, periodic=True)
    wavs = torch.stack([torch.from_numpy(np.load(p)) for p in clip_paths], dim=0)  # [20, 2, L]
    specs = wav_to_spec(wavs, 1024, win)  # [20, 4, 1024, 336]

    # Collect stats layer by layer in forward order using exact streaming activations of gn_m
    with torch.no_grad():
        # Helper to calibrate a DConv module on batches of 4
        def run_prefix_and_calib():
            # Run batches through gn_m, calibrating each FixedGroupNorm1 on the exact pre-norm tensor it sees!
            # Pass 1..K: since each FixedGroupNorm1 only depends on preceding layers, we calibrate all blocks
            # sequentially by hooking all FixedGroupNorm1 in forward order? Better: forward sequentially!
            N = specs.shape[0]
            xd = specs * (1.0 / 64.0)
            mean = xd.mean(dim=(1, 2, 3), keepdim=True)
            std = torch.sqrt((xd - mean).pow(2).mean(dim=(1, 2, 3), keepdim=True) + 1e-12)
            hs = (xd - mean) / (std + 1e-5)

            def calib_dconv(dconv, x_all, label):
                B, C, Fr, T = x_all.shape
                h = x_all.permute(0, 2, 1, 3).reshape(B * Fr, C, T)
                for bi, blk in enumerate(dconv.layers):
                    # Process in chunks to keep memory < 1 GB
                    m1_sum, v1_sum, n1 = 0.0, 0.0, 0
                    for s0 in range(0, h.shape[0], 256):
                        z1 = blk.conv1(h[s0 : s0 + 256])
                        m1_sum += float(z1.mean(dim=(1, 2)).sum())
                        v1_sum += float(z1.var(dim=(1, 2), unbiased=False).sum())
                        n1 += z1.shape[0]
                    blk.norm1.fixed_mean.fill_(m1_sum / n1)
                    blk.norm1.fixed_var.fill_(v1_sum / n1)

                    m2_sum, v2_sum, n2 = 0.0, 0.0, 0
                    for s0 in range(0, h.shape[0], 256):
                        z1 = blk.conv1(h[s0 : s0 + 256])
                        a1 = F.gelu(blk.norm1(z1))
                        z2 = blk.conv2(a1)
                        m2_sum += float(z2.mean(dim=(1, 2)).sum())
                        v2_sum += float(z2.var(dim=(1, 2), unbiased=False).sum())
                        n2 += z2.shape[0]
                    blk.norm2.fixed_mean.fill_(m2_sum / n2)
                    blk.norm2.fixed_var.fill_(v2_sum / n2)

                    # Advance h in chunks
                    outs = []
                    for s0 in range(0, h.shape[0], 256):
                        outs.append(blk(h[s0 : s0 + 256]))
                    h = torch.cat(outs, dim=0)
                    print(f"  [CALIB] {label}.b{bi}: m1={blk.norm1.fixed_mean.item():+.4f} v1={blk.norm1.fixed_var.item():.4f} | m2={blk.norm2.fixed_mean.item():+.4f} v2={blk.norm2.fixed_var.item():.4f}", flush=True)
                return h.view(B, Fr, C, T).permute(0, 2, 1, 3)

            skips = []
            for i, enc in enumerate(gn_m.encoder):
                outs = []
                for b0 in range(0, N, 4):
                    outs.append(F.gelu(enc.conv(hs[b0 : b0 + 4])))
                hc = torch.cat(outs, dim=0)
                hd = calib_dconv(enc.dconv, hc, f"enc{i}")
                outs2 = []
                for b0 in range(0, N, 4):
                    y = F.glu(enc.rewrite(hd[b0 : b0 + 4]), dim=1)
                    if i == 0:
                        y = y + gn_m.freq_emb
                    outs2.append(y)
                hs = torch.cat(outs2, dim=0)
                skips.append(hs)
                del hc, hd, outs, outs2
                gc.collect()

            # Bottleneck
            outs_b = []
            for b0 in range(0, N, 4):
                hb = hs[b0 : b0 + 4]
                Bb, Cb, Fr, Tb = hb.shape
                Tp = Tb // gn_m.tpool
                hd = hb.reshape(Bb * Cb * Fr, Tp, gn_m.tpool).mean(-1).reshape(Bb, Cb, Fr, Tp)
                tok = hd.permute(0, 3, 2, 1).reshape(Bb, Tp * Fr, Cb)
                tok = gn_m.norm_in(gn_m.up_proj(tok)) + gn_m.pe2
                for layer in gn_m.bot_layers:
                    tok = layer(tok)
                hb = gn_m.down_proj(tok).view(Bb, Tp, Fr, Cb).permute(0, 3, 2, 1)
                hb = hb.reshape(Bb * Cb * Fr, Tp, 1).expand(Bb * Cb * Fr, Tp, gn_m.tpool).reshape(Bb, Cb, Fr, Tb)
                outs_b.append(hb)
            hs = torch.cat(outs_b, dim=0)
            del outs_b
            gc.collect()

            # Decoder
            for j, dec in enumerate(gn_m.decoder):
                sk = skips.pop(-1)
                outs = []
                for b0 in range(0, N, 4):
                    outs.append(F.glu(dec.rewrite(hs[b0 : b0 + 4] + sk[b0 : b0 + 4]), dim=1))
                hr = torch.cat(outs, dim=0)
                hd = calib_dconv(dec.dconv, hr, f"dec{j}")
                outs2 = []
                for b0 in range(0, N, 4):
                    z = dec.conv_tr(hd[b0 : b0 + 4])[..., 2:-2, :]
                    if not dec.last:
                        z = F.gelu(z)
                    outs2.append(z)
                hs = torch.cat(outs2, dim=0)
                del sk, hr, hd, outs, outs2
                gc.collect()

        run_prefix_and_calib()

    # Sanity-check calibrated gn_fixed on 2 musdb30 clips BEFORE training!
    clips2 = load_musdb30(os.path.join(ROOT, "data/sets/musdb30"))[:2]
    r_ctrl = eval_musdb30_fp32(ctrl, clips2, "cpu", eval_bs=2)
    r_gn = eval_musdb30_fp32(gn_m, clips2, "cpu", eval_bs=2)
    print(f"[CALIB CHECK 2-clip musdb30] trained ctrl={r_ctrl['musdb30']:.3f} dB -> calibrated gn_fixed (0 fine-tune steps)={r_gn['musdb30']:.3f} dB (delta={r_gn['musdb30']-r_ctrl['musdb30']:+.3f} dB)", flush=True)

    pm = round(sum(p.numel() for p in gn_m.parameters()) / 1e6, 3)
    torch.save({
        "cfg": gn_cfg.to_dict(),
        "model": gn_m.state_dict(),
        "source": "r1_ctrl_s42/final_ema.pt",
        "method": "calibrated_from_trained_ctrl_20clips",
        "step0_2clip_delta": round(r_gn["musdb30"] - r_ctrl["musdb30"], 4),
    }, out_path)
    print(f"[INIT] r2_gn_fixed params={pm:.3f}M -> {out_path}", flush=True)
    del ctrl, gn_m, wavs, specs
    gc.collect()
    return pm


def compute_trained_ctrl_snr(configs: list[tuple[str, dict]], cache_path: str) -> dict:
    """Compute structural SNR for same-K=1024 configs against our TRAINED Round 1 control (8.77 dB)
    and band energies from our TRAINED Round 1 fullband_2048 model (8.92 dB)!"""
    db = json.load(open(cache_path)) if os.path.exists(cache_path) else {"band_energy": {}, "configs": {}}
    ck_key = lambda c: json.dumps(c, sort_keys=True)

    need_band = any(str(k) not in db["band_energy"] for k in (768, 1024, 1536, 2048))
    need_cfgs = [(n, c) for n, c in configs if ck_key(c) not in db["configs"]]
    if not need_band and not need_cfgs:
        return db

    clips = sorted(glob.glob(os.path.join(CLIPS_DIR, "clip_*.npy")))
    win = torch.hann_window(4096, periodic=True)
    calib_wavs = torch.stack([torch.from_numpy(np.load(p)) for p in clips[:4]], dim=0)
    score_wavs = torch.stack([torch.from_numpy(np.load(p)) for p in clips[8:18]], dim=0)
    L = calib_wavs.shape[-1]
    calib_2048 = wav_to_spec(calib_wavs, 2048, win)
    score_2048 = wav_to_spec(score_wavs, 2048, win)

    if need_band:
        ck2 = torch.load(R1_2048_PT, map_location="cpu", weights_only=False)
        t2048 = SpectralHTDemucsVoc(HtdConfig.from_dict(ck2["cfg"])).eval()
        t2048.load_state_dict(ck2["ema"], strict=True)
        ys = []
        with torch.no_grad():
            for i in range(0, 10, 2):
                ys.append(t2048.core(score_2048[i : i + 2]))
        y_full = torch.cat(ys, dim=0)
        w_full = spec_to_wav(y_full, L, win)[..., 4096:-4096]
        tot = float(w_full.pow(2).sum())
        for k in (768, 1024, 1536, 2048):
            if k == 2048:
                db["band_energy"][str(k)] = 0.0
            else:
                wk = spec_to_wav(y_full[:, :, :k, :], L, win)[..., 4096:-4096]
                db["band_energy"][str(k)] = round(float((w_full - wk).pow(2).sum()) / max(tot, 1e-12), 6)
        print("[ORACLE] Trained-2048 band energies:", db["band_energy"], flush=True)
        del t2048, y_full, w_full
        gc.collect()

    if need_cfgs:
        # Load trained R1 control as the K=1024 teacher!
        ck_c = torch.load(R1_CTRL_PT, map_location="cpu", weights_only=False)
        t_ctrl = SpectralHTDemucsVoc(HtdConfig.from_dict(ck_c["cfg"])).eval()
        t_ctrl.load_state_dict(ck_c["ema"], strict=True)
        # Recompute channel/FFN energies on trained control
        enc_e = [torch.zeros(c) for c in t_ctrl.chs]
        bot_e = torch.zeros(t_ctrl.bot_dim)
        ffn_e = [torch.zeros(2048) for _ in t_ctrl.keep_layers]
        with torch.no_grad():
            for i in range(0, 4, 2):
                x = calib_2048[i : i + 2, :, :1024, :]
                xd = x * (1.0 / 64.0)
                m_x = xd.mean(dim=(1, 2, 3), keepdim=True)
                s_x = torch.sqrt((xd - m_x).pow(2).mean(dim=(1, 2, 3), keepdim=True) + 1e-12)
                h = (xd - m_x) / (s_x + 1e-5)
                for idx_e, enc in enumerate(t_ctrl.encoder):
                    h = enc(h)
                    if idx_e == 0:
                        h = h + t_ctrl.freq_emb
                    enc_e[idx_e] += h.pow(2).mean(dim=(0, 2, 3))
                Bb, Cb, Fr, Tb = h.shape
                Tp = Tb // 2
                hd = h.reshape(Bb * Cb * Fr, Tp, 2).mean(-1).reshape(Bb, Cb, Fr, Tp)
                tok = t_ctrl.norm_in(t_ctrl.up_proj(hd.permute(0, 3, 2, 1).reshape(Bb, Tp * Fr, Cb))) + t_ctrl.pe2
                for li, layer in enumerate(t_ctrl.bot_layers):
                    bot_e += tok.pow(2).mean(dim=(0, 1))
                    ffn_e[li] += F.gelu(layer.linear1(layer.norm2(tok))).pow(2).mean(dim=(0, 1))
                    tok = layer(tok)
                bot_e += tok.pow(2).mean(dim=(0, 1))

        cache_ctrl = {
            "L": L,
            "calib_specs": calib_2048[:, :, :1024, :],
            "score_specs": score_2048[:, :, :1024, :],
            "enc_energy": [e / 2.0 for e in enc_e],
            "bot_energy": bot_e / 8.0,
            "ffn_energy": [e / 2.0 for e in ffn_e],
        }
        tc = precompute_teacher_calib(t_ctrl, cache_ctrl["calib_specs"])
        ts = torch.cat([t_ctrl.core(cache_ctrl["score_specs"][i : i + 2]) for i in range(0, 10, 2)], dim=0)

        for name, cdict in need_cfgs:
            cfg = HtdConfig.from_dict(cdict)
            if cfg.dim_f != 1024:
                # Pure band change (identical structure at K): structural SNR = inf (0 structural error)
                db["configs"][ck_key(cdict)] = {
                    "arm_key": name, "dim_f": cfg.dim_f, "snr_struct_ctrl": 99.0, "snr_spec_ctrl": 99.0,
                }
                print(f"  [CTRL-ORACLE] {name:22s} dim_f={cfg.dim_f} (pure band change) snr_struct_ctrl=99.0", flush=True)
                continue
            idx = select_indices(t_ctrl, cfg, cache_ctrl)
            student = init_student_sliced(t_ctrl, cfg, idx)
            ls_refit_student(t_ctrl, student, cache_ctrl["calib_specs"], idx, t_calib=tc, alpha=0.05)
            sc = score_student_vs_teacher(student, t_ctrl, cache_ctrl, t_score_k=ts, n_score=10)
            db["configs"][ck_key(cdict)] = {
                "arm_key": name, "dim_f": cfg.dim_f, "snr_struct_ctrl": sc["snr_struct"], "snr_spec_ctrl": sc["snr_spec"],
            }
            print(f"  [CTRL-ORACLE] {name:22s} dim_f={cfg.dim_f} snr_struct_ctrl={sc['snr_struct']:7.3f} dB", flush=True)
            del student
            gc.collect()

    json.dump(db, open(cache_path, "w"), indent=2)
    return db


def main():
    torch.set_num_threads(4)
    os.makedirs(INITS_R2, exist_ok=True)

    # 1. Build special R2 inits
    ffn_pt = os.path.join(INITS_R2, "r2_ffn2x.pt")
    gn_pt = os.path.join(INITS_R2, "r2_gn_fixed.pt")
    pm_ffn = build_ffn2x_init(ffn_pt)
    pm_gn = build_gn_fixed_init(R1_CTRL_PT, gn_pt)

    # 2. Define Round 2 Plan (8 GPUs, same 4400 steps, bs=6, same 1800-song corpus!)
    R2_JOBS = [
        ("r2_ctrl_s44",    0, 44, "ctrl",        "control", "Control seed 44 (Round 2 control replicate 1)",                         make_ctrl(),                                               "direct:inits/04573f0d-f3cf25b2.th", None),
        ("r2_ctrl_s45",    1, 45, "ctrl",        "control", "Control seed 45 (Round 2 control replicate 2)",                         make_ctrl(),                                               "direct:inits/04573f0d-f3cf25b2.th", None),
        ("r2_tpool4_s44",  2, 44, "tpool4",      "cut",     "2nd seed for tpool=4 (R1 was -0.096 dB, borderline)",                   make_ctrl(tpool=4),                                        "direct:inits/04573f0d-f3cf25b2.th", ["tpool4"]),
        ("r2_dec_no_bot2", 3, 44, "dec_no_bot2", "cut",     "Cut bottom 2 decoder DConvs (L2,L3): dconv_dec=(full,full,none,none)",  make_ctrl(dconv_dec=("full", "full", "none", "none")),     "direct:inits/04573f0d-f3cf25b2.th", None),
        ("r2_ffn2x",       4, 44, "ffn2x",       "cut",     "Cut transformer FFN from 4x (2048) to 2x (1024)",                       make_ctrl(t_hidden_scale=2.0),                             "inits/r2_ffn2x.pt",                 None),
        ("r2_band_768",    5, 44, "band_768",    "cut",     "Cut frequency band to 768 bins (8.3 kHz)",                              make_ctrl(dim_f=768),                                      "direct:inits/04573f0d-f3cf25b2.th", None),
        ("r2_band_1536",   6, 44, "band_1536",   "putback", "Put back frequency band to 1536 bins (16.5 kHz)",                       make_ctrl(dim_f=1536),                                     "direct:inits/04573f0d-f3cf25b2.th", None),
        ("r2_gn_fixed",    7, 44, "gn_fixed",    "cut",     "Fixed-stat GroupNorm in all DConvs, calibrated from trained R1 ctrl",   make_ctrl(dconv_enc=("gn_fixed",)*4, dconv_dec=("gn_fixed",)*4), "inits/r2_gn_fixed.pt",       None),
    ]

    jobs = []
    for name, gpu, seed, arm_key, kind, desc, cfg, init_spec, comps in R2_JOBS:
        j = {
            "gpu": gpu, "name": name, "arm_key": arm_key, "seed": seed,
            "kind": kind, "desc": desc, "cfg": cfg.to_dict(), "init": init_spec,
        }
        if comps:
            j["components"] = comps
        jobs.append(j)

    plan = {
        "round": 2,
        "teacher": "inits/vocft_t512.onnx",
        "defaults": {"bs": 6, "lr": 3e-4, "p_remix": 0.35},
        "jobs": jobs,
    }
    json.dump(plan, open(PLAN_R2, "w"), indent=2)
    print(f"Wrote {PLAN_R2}", flush=True)

    # 3. Compute trained-control structural SNR & refit oracle on Round 1's measured musdb30 deltas!
    an1 = json.load(open(R1_ANALYSIS))
    r1_rows = an1["rows"]
    all_cfgs = [("ctrl", make_ctrl().to_dict())]
    for r in r1_rows:
        all_cfgs.append((r["arm_key"], r["cfg"]))
    for j in jobs:
        if j["kind"] != "control":
            all_cfgs.append((j["arm_key"], j["cfg"]))

    feat_path = os.path.join(ABL, "oracle_features_ctrl.json")
    db = compute_trained_ctrl_snr(all_cfgs, feat_path)
    ck_key = lambda c: json.dumps(c, sort_keys=True)

    # Fit oracle on Round 1 measured deltas:
    #   delta(cfg) = -c_band * (E_band(K)^0.5 - E_band(1024)^0.5) - c_struct * E_w^p
    # Note: for tpool1 (put-back, better temporal res than ctrl), structural SNR vs tpool2 ctrl measures
    # difference from ctrl rather than loss — handle tpool1 separately or include only cuts (tpool>=2) in E_w fit!
    eb_ctrl = float(db["band_energy"]["1024"])
    # Band scale directly from R1 fullband_2048 measured delta (+0.2028 dB):
    r1_by_key = {r["arm_key"]: r for r in r1_rows}
    d_2048 = r1_by_key["fullband_2048"]["delta_db"]
    # delta(2048) = -c_band * (0 - eb_ctrl^0.5) = +c_band * sqrt(eb_ctrl)
    c_band = max(0.0, d_2048 / math.sqrt(max(eb_ctrl, 1e-12)))

    # Structural cuts in R1: dec_none, dec_no_top2, enc_d1, tpool4 (all at dim_f=1024, tpool>=2)
    cut_keys = ["dec_none", "dec_no_top2", "enc_d1", "tpool4"]
    ew_arr = []
    y_arr = []
    for k in cut_keys:
        snr = db["configs"][ck_key(r1_by_key[k]["cfg"])]["snr_struct_ctrl"]
        ew = 0.0 if snr > 25.0 else 10.0 ** (-max(-20.0, snr) / 10.0)
        ew_arr.append(ew)
        y_arr.append(r1_by_key[k]["delta_db"])
    ew_arr = np.array(ew_arr)
    y_arr = np.array(y_arr)

    def loss_s(pr):
        cs, ps = pr
        if cs < 0 or ps < 0.05 or ps > 2.0:
            return 1e9
        return float(np.mean((-cs * np.power(ew_arr, ps) - y_arr) ** 2))

    best = None
    for x0 in ([0.5, 0.35], [1.0, 0.5], [0.3, 0.25], [0.8, 0.2], [2.0, 0.8]):
        res = minimize(loss_s, x0, method="Nelder-Mead", options={"maxiter": 5000})
        if best is None or res.fun < best.fun:
            best = res
    c_s, p_s = float(best.x[0]), float(best.x[1])
    yhat = -c_s * np.power(ew_arr, p_s)
    train_rms = math.sqrt(float(np.mean((yhat - y_arr) ** 2)))

    # LOO RMS over the 4 structural cuts
    loo = []
    for i in range(len(y_arr)):
        m = np.arange(len(y_arr)) != i
        def li(pr):
            cs, ps = pr
            if cs < 0 or ps < 0.05 or ps > 2.0:
                return 1e9
            return float(np.mean((-cs * np.power(ew_arr[m], ps) - y_arr[m]) ** 2))
        ri = minimize(li, [c_s, p_s], method="Nelder-Mead", options={"maxiter": 3000})
        loo.append(-ri.x[0] * (ew_arr[i] ** ri.x[1]) - y_arr[i])
    loo_rms = math.sqrt(float(np.mean(np.square(loo))))
    sigma_res = max(train_rms * math.sqrt(len(y_arr) / max(len(y_arr) - 2, 1)), loo_rms, 0.08)

    fit_info = {
        "stage": "refit_r1_for_r2",
        "teacher": "r1_ctrl_s42 (trained 8.769 dB) + r1_fullband_2048 (trained 8.923 dB)",
        "c_band": round(c_band, 5),
        "p_band": 0.5,
        "eb_ctrl": eb_ctrl,
        "c_struct": round(c_s, 5),
        "p_struct": round(p_s, 5),
        "train_rms": round(train_rms, 4),
        "loo_rms": round(loo_rms, 4),
        "sigma_res": round(sigma_res, 4),
        "sd_seed_r1": an1["sd_seed"],
        "r1_cut_fit": [
            {"arm_key": k, "snr_struct_ctrl": db["configs"][ck_key(r1_by_key[k]["cfg"])]["snr_struct_ctrl"],
             "actual": round(float(y), 4), "pred": round(float(yh), 4)}
            for k, y, yh in zip(cut_keys, y_arr, yhat)
        ],
    }
    json.dump(fit_info, open(os.path.join(ABL, "oracle_fit_r1.json"), "w"), indent=2)
    print("\n=== Refitted Oracle (R1 -> R2) ===")
    print(json.dumps(fit_info, indent=2), flush=True)

    # 4. Commit Round 2 pre-training predictions to predictions.jsonl BEFORE renting!
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    sd_seed = an1["sd_seed"]
    var_tot = sigma_res ** 2 + (sd_seed ** 2) * (1.0 + 0.5)
    t_crit = float(student_t.ppf(0.975, 2))  # conservative df=2
    half_pi = t_crit * math.sqrt(var_tot)

    recs = []
    for j in jobs:
        if j["kind"] == "control":
            continue
        k = j["arm_key"]
        cf = db["configs"][ck_key(j["cfg"])]
        snr = cf["snr_struct_ctrl"]
        ew = 0.0 if snr > 25.0 else 10.0 ** (-max(-20.0, snr) / 10.0)
        eb = float(db["band_energy"][str(j["cfg"]["dim_f"])])
        pred = -c_band * (math.sqrt(eb) - math.sqrt(eb_ctrl)) - c_s * (ew ** p_s)

        # Additive baseline: for repeats (tpool4) use R1 measured mean; for dec_no_bot2 use (dec_none - dec_no_top2)
        add_pred = None
        add_note = None
        if k == "tpool4":
            add_pred = r1_by_key["tpool4"]["delta_db"]
            add_note = "R1 measured mean for tpool4"
        elif k == "dec_no_bot2":
            add_pred = round(r1_by_key["dec_none"]["delta_db"] - r1_by_key["dec_no_top2"]["delta_db"], 4)
            add_note = "Implied additive residual: dec_none - dec_no_top2"

        rec = {
            "round": 2,
            "stage": "refit_r1_for_r2",
            "timestamp": ts,
            "arm_key": k,
            "name": j["name"],
            "kind": j["kind"],
            "cfg": j["cfg"],
            "snr_struct_ctrl": snr,
            "band_energy": eb,
            "oracle_delta_pred": round(float(pred), 4),
            "oracle_pi_lo": round(float(pred - half_pi), 4),
            "oracle_pi_hi": round(float(pred + half_pi), 4),
            "additive_delta_pred": add_pred,
            "additive_note": add_note,
            "oracle_fit_params": {"c_band": fit_info["c_band"], "c_struct": fit_info["c_struct"], "p_struct": fit_info["p_struct"], "loo_rms": fit_info["loo_rms"]},
        }
        recs.append(rec)
        print(f"  [PRED R2] {k:16s} snr={snr:6.2f} dB -> oracle={rec['oracle_delta_pred']:+.3f} [{rec['oracle_pi_lo']:+.3f}, {rec['oracle_pi_hi']:+.3f}] | add={add_pred}", flush=True)

    with open(PRED_OUT, "a") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(f"Committed {len(recs)} Round 2 predictions to {PRED_OUT}", flush=True)


if __name__ == "__main__":
    main()
