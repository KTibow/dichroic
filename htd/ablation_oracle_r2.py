"""Low-memory (<1.2 GB RSS) oracle refit on Round 1 measurements & pre-training predictions for Round 2.

Uses n_calib=2 and 1-clip scoring chunks against our trained Round 1 control (r1_ctrl_s42, 8.769 dB)
plus the already-measured trained-2048 band energies. Appends Round 2 predictions to predictions.jsonl.
"""
from __future__ import annotations

import gc
import glob
import json
import math
import os
import resource
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import minimize
from scipy.stats import t as student_t

ROOT = "/home/kendell/Code/dichroic"
sys.path.insert(0, ROOT)
from htd.arch import HtdConfig, SpectralHTDemucsVoc
from htd.ablation_prep_r1 import make_ctrl
from htd.quality_oracle import (
    CLIPS_DIR,
    init_student_sliced,
    ls_refit_student,
    precompute_teacher_calib,
    select_indices,
    spec_to_wav,
    wav_to_spec,
)

ABL = os.path.join(ROOT, "results", "ablation")
PLAN_R2 = os.path.join(ABL, "plan_r2.json")
R1_ANALYSIS = os.path.join(ABL, "analysis_r1.json")
R1_CTRL_PT = os.path.join(ABL, "runs", "r1_ctrl_s42", "final_ema.pt")
PARENT_PTS = {
    768: os.path.join(ABL, "runs", "r2_band_768", "final_ema.pt"),
    1024: os.path.join(ABL, "runs", "r1_ctrl_s42", "final_ema.pt"),
    1536: os.path.join(ABL, "runs", "r2_band_1536", "final_ema.pt"),
    2048: os.path.join(ABL, "runs", "r1_fullband_2048", "final_ema.pt"),
}
FEAT_OUT = os.path.join(ABL, "oracle_features_ctrl.json")
FIT_OUT = os.path.join(ABL, "oracle_fit_r1.json")
PRED_OUT = os.path.join(ABL, "predictions.jsonl")

# Measured from trained r1_fullband_2048 (8.923 dB) on clips 08..17 before OOM:
BAND_ENERGY_2048 = {"768": 0.022033, "1024": 0.004786, "1536": 9e-06, "2048": 0.0}


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def score_1by1(student: SpectralHTDemucsVoc, t_score_wavs: list[torch.Tensor], score_specs: torch.Tensor, L: int) -> float:
    win = torch.hann_window(4096, periodic=True)
    sig_w, err_w = 0.0, 0.0
    with torch.no_grad():
        for i in range(len(t_score_wavs)):
            ys = student.core(score_specs[i : i + 1])
            yw = spec_to_wav(ys, L, win)[..., 4096:-4096]
            tw = t_score_wavs[i]
            sig_w += float(tw.pow(2).sum())
            err_w += float((tw - yw).pow(2).sum())
            del ys, yw
    return round(10.0 * math.log10(sig_w / (err_w + 1e-12)), 3)


def is_pure_band_parent(c: dict) -> bool:
    """True iff config has identical structure to the trained full-DConv tpool=2 FFN4x parent at its dim_f."""
    base = make_ctrl(dim_f=c["dim_f"]).to_dict()
    return c == base


def compute_ctrl_features(configs: list[tuple[str, dict]], force_recompute_non1024: bool = False) -> dict:
    """Compute same-K trained-parent structural SNR for ANY config (768/1024/1536/2048), streaming 1 clip at a time.

    Fixes the bug where non-1024 configs with structural cuts (e.g. 1536 + gn_fixed or 1536 + c3=256)
    were erroneously assigned snr_struct = 99.0. Now only true pure-band parents get 99.0; any cut at
    dim_f != 1024 is LS-refit and scored against its own same-K trained parent (PARENT_PTS[K]).
    """
    db = json.load(open(FEAT_OUT)) if os.path.exists(FEAT_OUT) else {"band_energy": dict(BAND_ENERGY_2048), "configs": {}}
    ck_key = lambda c: json.dumps(c, sort_keys=True)
    need = []
    for n, c in configs:
        k = ck_key(c)
        if k not in db["configs"]:
            need.append((n, c))
        elif force_recompute_non1024 and c["dim_f"] != 1024 and not is_pure_band_parent(c):
            need.append((n, c))
    if not need:
        return db

    # Group needed configs by dim_f so we load at most ONE same-K trained parent at a time (<1.5 GB RSS)
    by_k: dict[int, list[tuple[str, dict]]] = {}
    for n, c in need:
        if is_pure_band_parent(c):
            db["configs"][ck_key(c)] = {"arm_key": n, "dim_f": c["dim_f"], "snr_struct_ctrl": 99.0}
            print(f"  [CTRL-ORACLE] {n:24s} dim_f={c['dim_f']} (exact same-K parent) snr=99.0", flush=True)
        else:
            by_k.setdefault(int(c["dim_f"]), []).append((n, c))

    clips = sorted(glob.glob(os.path.join(CLIPS_DIR, "clip_*.npy")))
    win = torch.hann_window(4096, periodic=True)

    for K, group in sorted(by_k.items()):
        assert K in PARENT_PTS and os.path.exists(PARENT_PTS[K]), f"Missing trained same-K parent for dim_f={K}"
        # Stream 1 calib clip for K>=1536 (keeps peak RSS < 1.8 GB) or 2 calib clips for K<=1024
        n_cal = 1 if K >= 1536 else 2
        calib_wavs = torch.stack([torch.from_numpy(np.load(p)) for p in clips[:n_cal]], dim=0)
        L = calib_wavs.shape[-1]
        calib_k = wav_to_spec(calib_wavs, K, win)
        del calib_wavs
        gc.collect()

        ck_p = torch.load(PARENT_PTS[K], map_location="cpu", weights_only=False)
        t_par = SpectralHTDemucsVoc(HtdConfig.from_dict(ck_p["cfg"])).eval()
        t_par.load_state_dict(ck_p["ema"], strict=True)
        del ck_p
        gc.collect()

        # Channel/FFN energies on calib_k
        enc_e = [torch.zeros(c) for c in t_par.chs]
        bot_e = torch.zeros(t_par.bot_dim)
        ffn_e = [torch.zeros(2048) for _ in t_par.keep_layers]
        with torch.no_grad():
            xd = calib_k * (1.0 / 64.0)
            mx = xd.mean(dim=(1, 2, 3), keepdim=True)
            sx = torch.sqrt((xd - mx).pow(2).mean(dim=(1, 2, 3), keepdim=True) + 1e-12)
            h = (xd - mx) / (sx + 1e-5)
            for idx_e, enc in enumerate(t_par.encoder):
                h = enc(h)
                if idx_e == 0:
                    h = h + t_par.freq_emb
                enc_e[idx_e] += h.pow(2).mean(dim=(0, 2, 3))
            Bb, Cb, Fr, Tb = h.shape
            Tp = Tb // t_par.tpool
            hd = h.reshape(Bb * Cb * Fr, Tp, t_par.tpool).mean(-1).reshape(Bb, Cb, Fr, Tp) if t_par.tpool > 1 else h
            tok = t_par.norm_in(t_par.up_proj(hd.permute(0, 3, 2, 1).reshape(Bb, Tp * Fr, Cb))) + t_par.pe2
            for li, layer in enumerate(t_par.bot_layers):
                bot_e += tok.pow(2).mean(dim=(0, 1))
                ffn_e[li] += F.gelu(layer.linear1(layer.norm2(tok))).pow(2).mean(dim=(0, 1))
                tok = layer(tok)
            bot_e += tok.pow(2).mean(dim=(0, 1))
            del xd, h, hd, tok

        # Precompute teacher target wavs streaming 1 clip at a time (8 score clips, NO full score_specs tensor!)
        t_score_wavs = []
        score_paths = clips[8:16]
        with torch.no_grad():
            for p in score_paths:
                w1 = torch.from_numpy(np.load(p)).unsqueeze(0)
                s1 = wav_to_spec(w1, K, win)
                yt = t_par.core(s1)
                t_score_wavs.append(spec_to_wav(yt, L, win)[..., 4096:-4096].clone())
                del w1, s1, yt
        gc.collect()

        cache_k = {
            "L": L,
            "enc_energy": enc_e,
            "bot_energy": bot_e / (len(t_par.keep_layers) + 1),
            "ffn_energy": ffn_e,
        }
        tc = precompute_teacher_calib(t_par, calib_k)
        print(f"  [MEM K={K}] after teacher calib (n_cal={n_cal}): peak RSS={rss_mb():.0f} MB", flush=True)

        for n, c in group:
            cfg = HtdConfig.from_dict(c)
            idx = select_indices(t_par, cfg, cache_k)
            student = init_student_sliced(t_par, cfg, idx)
            ls_refit_student(t_par, student, calib_k, idx, t_calib=tc, alpha=0.05)
            # Score streaming 1 clip at a time!
            sig_w, err_w = 0.0, 0.0
            with torch.no_grad():
                for i, p in enumerate(score_paths):
                    w1 = torch.from_numpy(np.load(p)).unsqueeze(0)
                    s1 = wav_to_spec(w1, K, win)
                    ys = student.core(s1)
                    yw = spec_to_wav(ys, L, win)[..., 4096:-4096]
                    tw = t_score_wavs[i]
                    sig_w += float(tw.pow(2).sum())
                    err_w += float((tw - yw).pow(2).sum())
                    del w1, s1, ys, yw
            snr = round(10.0 * math.log10(sig_w / (err_w + 1e-12)), 3)
            db["configs"][ck_key(c)] = {"arm_key": n, "dim_f": cfg.dim_f, "snr_struct_ctrl": snr}
            print(f"  [CTRL-ORACLE K={K}] {n:24s} snr={snr:7.3f} dB (peak RSS={rss_mb():.0f} MB)", flush=True)
            del student, idx
            gc.collect()

        del t_par, tc, t_score_wavs, calib_k
        gc.collect()

    json.dump(db, open(FEAT_OUT, "w"), indent=2)
    return db


def main():
    torch.set_num_threads(4)
    an1 = json.load(open(R1_ANALYSIS))
    plan2 = json.load(open(PLAN_R2))
    r1_rows = an1["rows"]
    r1_by_key = {r["arm_key"]: r for r in r1_rows}

    all_cfgs = [("ctrl", make_ctrl().to_dict())]
    for r in r1_rows:
        all_cfgs.append((r["arm_key"], r["cfg"]))
    for j in plan2["jobs"]:
        if j["kind"] != "control":
            all_cfgs.append((j["arm_key"], j["cfg"]))

    db = compute_ctrl_features(all_cfgs)
    ck_key = lambda c: json.dumps(c, sort_keys=True)

    eb_ctrl = float(db["band_energy"]["1024"])
    d_2048 = r1_by_key["fullband_2048"]["delta_db"]
    c_band = max(0.0, d_2048 / math.sqrt(max(eb_ctrl, 1e-12)))

    cut_keys = ["dec_none", "dec_no_top2", "enc_d1", "tpool4"]
    ew_arr, y_arr = [], []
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
    json.dump(fit_info, open(FIT_OUT, "w"), indent=2)
    print("\n=== Refitted Oracle (R1 -> R2) ===")
    print(json.dumps(fit_info, indent=2), flush=True)

    # Commit Round 2 pre-training predictions to predictions.jsonl (remove any stale refit_r1_for_r2 first)
    existing = [json.loads(l) for l in open(PRED_OUT) if l.strip()] if os.path.exists(PRED_OUT) else []
    existing = [r for r in existing if r.get("stage") != "refit_r1_for_r2"]

    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    sd_seed = an1["sd_seed"]
    var_tot = sigma_res ** 2 + (sd_seed ** 2) * (1.0 + 0.5)
    t_crit = float(student_t.ppf(0.975, 2))
    half_pi = t_crit * math.sqrt(var_tot)

    recs = []
    for j in plan2["jobs"]:
        if j["kind"] == "control":
            continue
        k = j["arm_key"]
        cf = db["configs"][ck_key(j["cfg"])]
        snr = cf["snr_struct_ctrl"]
        ew = 0.0 if snr > 25.0 else 10.0 ** (-max(-20.0, snr) / 10.0)
        eb = float(db["band_energy"][str(j["cfg"]["dim_f"])])
        pred = -c_band * (math.sqrt(eb) - math.sqrt(eb_ctrl)) - c_s * (ew ** p_s)

        add_pred, add_note = None, None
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

    with open(PRED_OUT, "w") as f:
        for r in existing + recs:
            f.write(json.dumps(r) + "\n")
    print(f"Committed {len(recs)} Round 2 pre-training predictions to {PRED_OUT} (peak RSS={rss_mb():.0f} MB)", flush=True)


if __name__ == "__main__":
    main()
