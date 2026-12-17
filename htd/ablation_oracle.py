"""Refit htd/quality_oracle.py on controlled musdb30 ablation measurements and compare against an additive model.

Fixes two issues in the legacy oracle:
  1. Uses the true un-cut spectral teacher (tpool=1, same-K, full DConv, FFN 4x from 04573f0d) so putting back
     tpool=1 has E_w = 0 instead of being penalized against a tpool=2 teacher.
  2. Replaces hard-coded legacy Q_FULL_K constants with a physics-based vocal band energy feature E_band(K)
     measured on the 2048-bin teacher outputs, calibrated directly on our measured musdb30 paired deltas.
"""
from __future__ import annotations

import argparse
import gc
import glob
import json
import math
import os
import sys
import time
from typing import Any

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import t as student_t

ROOT = "/home/kendell/Code/dichroic"
sys.path.insert(0, ROOT)
from htd.arch import HtdConfig, SpectralHTDemucsVoc
from htd.quality_oracle import (
    CKPT_PATH,
    CLIPS_DIR,
    init_student_sliced,
    ls_refit_student,
    precompute_teacher_calib,
    score_student_vs_teacher,
    select_indices,
    spec_to_wav,
    wav_to_spec,
)

ABL = os.path.join(ROOT, "results", "ablation")
FEAT_CACHE = os.path.join(ABL, "oracle_features.json")


def make_tp1_teacher(dim_f: int) -> SpectralHTDemucsVoc:
    cfg = HtdConfig(
        dim_f=dim_f,
        dim_t=336,
        chs=(48, 96, 192, 384),
        dconv_enc=("full",) * 4,
        dconv_dec=("full",) * 4,
        tpool=1,
        keep_layers=(0, 2, 4),
        bot_dim=512,
        t_hidden_scale=4.0,
        t_heads=8,
    )
    m = SpectralHTDemucsVoc(cfg).eval()
    m.load_from_htdemucs_ckpt(CKPT_PATH)
    return m


def load_2048_cache() -> dict:
    clips = sorted(glob.glob(os.path.join(CLIPS_DIR, "clip_*.npy")))
    assert len(clips) >= 18
    win = torch.hann_window(4096, periodic=True)

    def load_s(ps):
        wavs = torch.stack([torch.from_numpy(np.load(p)) for p in ps], dim=0)
        return wav_to_spec(wavs, 2048, win), wavs.shape[-1]

    calib_specs, L = load_s(clips[:4])
    score_specs, _ = load_s(clips[8:18])
    old = torch.load(os.path.join(ROOT, "htd", "cache", "teacher_cache.pt"), map_location="cpu", weights_only=False)
    return {
        "L": L,
        "calib_specs": calib_specs,
        "score_specs": score_specs,
        "enc_energy": old["enc_energy"],
        "bot_energy": old["bot_energy"],
        "ffn_energy": old["ffn_energy"],
    }


def compute_band_energies(cache: dict, ks=(768, 1024, 1536, 2048)) -> dict[int, float]:
    """Fraction of 2048-bin teacher vocal waveform energy lost above bin K (on 10 held-out clips)."""
    win = torch.hann_window(4096, periodic=True)
    L = cache["L"]
    t2048 = make_tp1_teacher(2048)
    ys = []
    with torch.no_grad():
        for i in range(0, 10, 2):
            ys.append(t2048.core(cache["score_specs"][i : i + 2, :, :2048, :]))
    y_full = torch.cat(ys, dim=0)
    w_full = spec_to_wav(y_full, L, win)[..., 4096:-4096]
    tot = float(w_full.pow(2).sum())
    out = {}
    for k in ks:
        if k == 2048:
            out[k] = 0.0
        else:
            wk = spec_to_wav(y_full[:, :, :k, :], L, win)[..., 4096:-4096]
            err = float((w_full - wk).pow(2).sum())
            out[k] = round(err / max(tot, 1e-12), 6)
    del t2048, y_full, w_full
    gc.collect()
    return out


class Tp1TeacherBank:
    def __init__(self, cache: dict):
        self.cache = cache
        self.n_calib = 4
        self.n_score = 10
        self.bank: dict[int, tuple] = {}

    def get(self, K: int):
        if K not in self.bank:
            self.bank.clear()
            gc.collect()
            tk = make_tp1_teacher(K)
            tc = precompute_teacher_calib(tk, self.cache["calib_specs"][:4, :, :K, :])
            ts = []
            with torch.no_grad():
                for i in range(0, 10, 2):
                    ts.append(tk.core(self.cache["score_specs"][i : i + 2, :, :K, :]))
            self.bank[K] = (tk, tc, torch.cat(ts, dim=0))
        return self.bank[K]


def cfg_key(cfg_dict: dict) -> str:
    return json.dumps(cfg_dict, sort_keys=True)


def compute_features(configs: list[tuple[str, dict]]) -> dict:
    """Compute (or load cached) tp1-referenced snr_struct and band_energy for a list of (arm_key, cfg_dict)."""
    torch.set_num_threads(4)
    db = json.load(open(FEAT_CACHE)) if os.path.exists(FEAT_CACHE) else {"band_energy": {}, "configs": {}}

    need_band = any(str(k) not in db["band_energy"] for k in (768, 1024, 1536, 2048))
    need_cfgs = [(name, c) for name, c in configs if cfg_key(c) not in db["configs"]]
    if not need_band and not need_cfgs:
        return db

    cache = load_2048_cache()
    if need_band:
        be = compute_band_energies(cache)
        for k, v in be.items():
            db["band_energy"][str(k)] = v
        print("Computed band energies:", db["band_energy"], flush=True)

    if need_cfgs:
        bank = Tp1TeacherBank(cache)
        for name, cdict in sorted(need_cfgs, key=lambda x: x[1]["dim_f"]):
            cfg = HtdConfig.from_dict(cdict)
            tk, tc, ts = bank.get(cfg.dim_f)
            idx = select_indices(tk, cfg, cache)
            student = init_student_sliced(tk, cfg, idx)
            ls_refit_student(tk, student, cache["calib_specs"][:4, :, : cfg.dim_f, :], idx, t_calib=tc, alpha=0.05)
            sc = score_student_vs_teacher(student, tk, cache, t_score_k=ts, n_score=10)
            db["configs"][cfg_key(cdict)] = {
                "arm_key": name,
                "dim_f": cfg.dim_f,
                "snr_struct_tp1": sc["snr_struct"],
                "snr_spec_tp1": sc["snr_spec"],
            }
            print(f"  [FEAT] {name:24s} dim_f={cfg.dim_f} snr_struct_tp1={sc['snr_struct']:7.3f} dB", flush=True)
            del student
            gc.collect()

    os.makedirs(os.path.dirname(FEAT_CACHE), exist_ok=True)
    json.dump(db, open(FEAT_CACHE, "w"), indent=2)
    return db


def ew_from_snr(snr: float) -> float:
    if snr > 25.0:
        return 0.0
    return 10.0 ** (-max(-20.0, snr) / 10.0)


def fit_oracle(measured_rows: list[dict], ctrl_cfg: dict, db: dict, sd_seed: float, n_ctrl: int = 2) -> dict:
    """Fit delta_db = -c_band * (E_band(K)^p_b - E_band(1024)^p_b) - c_struct * (E_w^p - E_w_ctrl^p)."""
    ctrl_feat = db["configs"][cfg_key(ctrl_cfg)]
    ew_ctrl = ew_from_snr(ctrl_feat["snr_struct_tp1"])
    eb_ctrl = float(db["band_energy"][str(ctrl_cfg["dim_f"])])

    # Training points: include ctrl at (0, 0) + all measured arms
    X_ew, X_eb, Y = [ew_ctrl], [eb_ctrl], [0.0]
    names = ["ctrl"]
    distinct_ks = {ctrl_cfg["dim_f"]}
    for r in measured_rows:
        cf = db["configs"][cfg_key(r["cfg"])]
        X_ew.append(ew_from_snr(cf["snr_struct_tp1"]))
        X_eb.append(float(db["band_energy"][str(r["cfg"]["dim_f"])]))
        Y.append(float(r["delta_db"]))
        names.append(r["arm_key"])
        distinct_ks.add(r["cfg"]["dim_f"])

    X_ew = np.array(X_ew, dtype=np.float64)
    X_eb = np.array(X_eb, dtype=np.float64)
    Y = np.array(Y, dtype=np.float64)

    fit_pb = len(distinct_ks) >= 3

    def pred_vec(params, ew_arr, eb_arr):
        if fit_pb:
            c_b, p_b, c_s, p_s = params
        else:
            c_b, c_s, p_s = params
            p_b = 0.5
        return -c_b * (np.power(eb_arr, p_b) - (eb_ctrl ** p_b)) - c_s * (np.power(ew_arr, p_s) - (ew_ctrl ** p_s))

    def loss(params):
        if fit_pb:
            c_b, p_b, c_s, p_s = params
            if c_b < 0 or p_b < 0.1 or p_b > 2.0 or c_s < 0 or p_s < 0.05 or p_s > 2.0:
                return 1e9
        else:
            c_b, c_s, p_s = params
            if c_b < 0 or c_s < 0 or p_s < 0.05 or p_s > 2.0:
                return 1e9
        p = pred_vec(params, X_ew, X_eb)
        return float(np.mean((p - Y) ** 2))

    best = None
    inits = (
        [[5.0, 0.5, 0.5, 0.35], [10.0, 0.35, 1.0, 0.5], [2.0, 0.7, 0.2, 0.25]]
        if fit_pb
        else [[5.0, 0.5, 0.35], [10.0, 1.0, 0.5], [2.0, 0.2, 0.25], [1.0, 0.8, 0.2]]
    )
    for x0 in inits:
        res = minimize(loss, x0, method="Nelder-Mead", options={"maxiter": 5000})
        if best is None or res.fun < best.fun:
            best = res

    params = [float(x) for x in best.x]
    if fit_pb:
        c_b, p_b, c_s, p_s = params
    else:
        c_b, c_s, p_s = params
        p_b = 0.5

    yhat = pred_vec(best.x, X_ew, X_eb)
    resid = Y - yhat
    n_pts = len(Y) - 1  # exclude pinned ctrl (0,0)
    n_par = 4 if fit_pb else 3
    df_res = max(1, n_pts - n_par)
    sigma_res = math.sqrt(float(np.sum(resid[1:] ** 2)) / df_res) if n_pts > 0 else 0.3
    train_rms = math.sqrt(float(np.mean(resid[1:] ** 2))) if n_pts > 0 else 0.0

    # Also compute LOO RMS over non-ctrl points
    loo_errs = []
    for i in range(1, len(Y)):
        mask = np.arange(len(Y)) != i
        def loss_i(pr):
            if fit_pb:
                cb, pb, cs, ps = pr
                if cb < 0 or pb < 0.1 or pb > 2.0 or cs < 0 or ps < 0.05 or ps > 2.0:
                    return 1e9
            else:
                cb, cs, ps = pr
                if cb < 0 or cs < 0 or ps < 0.05 or ps > 2.0:
                    return 1e9
            return float(np.mean((pred_vec(pr, X_ew[mask], X_eb[mask]) - Y[mask]) ** 2))
        ri = minimize(loss_i, best.x, method="Nelder-Mead", options={"maxiter": 3000})
        pi = float(pred_vec(ri.x, np.array([X_ew[i]]), np.array([X_eb[i]]))[0])
        loo_errs.append(pi - Y[i])
    loo_rms = math.sqrt(float(np.mean(np.square(loo_errs)))) if loo_errs else sigma_res

    return {
        "c_band": round(c_b, 5),
        "p_band": round(p_b, 5),
        "c_struct": round(c_s, 5),
        "p_struct": round(p_s, 5),
        "ew_ctrl": round(ew_ctrl, 6),
        "eb_ctrl": round(eb_ctrl, 6),
        "n_train": n_pts,
        "df_res": df_res,
        "train_rms": round(train_rms, 4),
        "loo_rms": round(loo_rms, 4),
        "sigma_res": round(max(sigma_res, loo_rms), 4),
        "sd_seed": round(sd_seed, 5),
        "n_ctrl": n_ctrl,
        "train_fit": [{"arm_key": n, "actual": round(float(y), 4), "pred": round(float(yh), 4)} for n, y, yh in zip(names, Y, yhat)],
    }


def predict_candidate(fit: dict, cfg_dict: dict, db: dict, n_seeds_planned: int = 1) -> dict:
    cf = db["configs"][cfg_key(cfg_dict)]
    ew = ew_from_snr(cf["snr_struct_tp1"])
    eb = float(db["band_energy"][str(cfg_dict["dim_f"])])
    pred = (
        -fit["c_band"] * ((eb ** fit["p_band"]) - (fit["eb_ctrl"] ** fit["p_band"]))
        - fit["c_struct"] * ((ew ** fit["p_struct"]) - (fit["ew_ctrl"] ** fit["p_struct"]))
    )
    # 95% prediction interval combining oracle residual SD and expected seed noise
    var_tot = (fit["sigma_res"] ** 2) + (fit["sd_seed"] ** 2) * (1.0 / n_seeds_planned + 1.0 / max(fit["n_ctrl"], 1))
    t_crit = float(student_t.ppf(0.975, max(fit["df_res"], 2)))
    half = t_crit * math.sqrt(var_tot)
    return {
        "snr_struct_tp1": cf["snr_struct_tp1"],
        "band_energy": eb,
        "oracle_delta_pred": round(float(pred), 4),
        "oracle_pi_lo": round(float(pred - half), 4),
        "oracle_pi_hi": round(float(pred + half), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--analysis", required=True, help="Path to results/ablation/analysis.json from completed rounds")
    ap.add_argument("--plan", required=True, help="Path to upcoming round plan JSON")
    ap.add_argument("--stage", required=True, help="Stage label e.g. refit_r1_for_r2 or refit_r2_for_r3")
    ap.add_argument("--preds_out", default=os.path.join(ABL, "predictions.jsonl"))
    ap.add_argument("--fit_out", default="")
    a = ap.parse_args()

    an = json.load(open(a.analysis))
    plan = json.load(open(a.plan))
    measured = [r for r in an["rows"] if r.get("verdict") != "INVALID (Rule 6)"]

    # Find control cfg from plan
    ctrl_job = next(j for j in plan["jobs"] if j["kind"] == "control")
    ctrl_cfg = ctrl_job["cfg"]

    all_cfgs = [("ctrl", ctrl_cfg)]
    for r in measured:
        all_cfgs.append((r["arm_key"], r["cfg"]))
    for j in plan["jobs"]:
        if j["kind"] != "control":
            all_cfgs.append((j["arm_key"], j["cfg"]))

    db = compute_features(all_cfgs)
    fit = fit_oracle(measured, ctrl_cfg, db, sd_seed=an["sd_seed"], n_ctrl=2)
    print("\n=== Refitted Quality Oracle ===")
    print(json.dumps(fit, indent=2), flush=True)
    if a.fit_out:
        json.dump(fit, open(a.fit_out, "w"), indent=2)

    # Also build additive lookup from measured single cuts
    meas_by_key = {r["arm_key"]: r for r in measured}

    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    new_recs = []
    seen = set()
    for j in plan["jobs"]:
        if j["kind"] == "control":
            continue
        k = j["arm_key"]
        if k in seen:
            continue
        seen.add(k)
        pr = predict_candidate(fit, j["cfg"], db, n_seeds_planned=1)
        # Additive baseline if this arm is a repeat or a combination of measured cuts (`components` list in plan)
        add_pred, add_lo, add_hi = None, None, None
        comps = j.get("components")
        if comps and all(c in meas_by_key for c in comps):
            add_pred = round(sum(meas_by_key[c]["delta_db"] for c in comps), 4)
            se_add = math.sqrt(sum(meas_by_key[c]["se_total"] ** 2 for c in comps))
            add_lo = round(add_pred - 1.96 * se_add, 4)
            add_hi = round(add_pred + 1.96 * se_add, 4)
        elif k in meas_by_key:
            add_pred = meas_by_key[k]["delta_db"]
            add_lo = meas_by_key[k]["ci95_lo"]
            add_hi = meas_by_key[k]["ci95_hi"]

        rec = {
            "round": plan["round"],
            "stage": a.stage,
            "timestamp": ts,
            "arm_key": k,
            "name": j["name"],
            "kind": j["kind"],
            "cfg": j["cfg"],
            **pr,
            "additive_delta_pred": add_pred,
            "additive_pi_lo": add_lo,
            "additive_pi_hi": add_hi,
            "oracle_fit_params": {k2: fit[k2] for k2 in ("c_band", "p_band", "c_struct", "p_struct", "train_rms", "loo_rms")},
        }
        new_recs.append(rec)
        print(f"  [PRED R{plan['round']}] {k:24s} oracle={rec['oracle_delta_pred']:+.3f} [{rec['oracle_pi_lo']:+.3f}, {rec['oracle_pi_hi']:+.3f}] | additive={add_pred}", flush=True)

    with open(a.preds_out, "a") as f:
        for r in new_recs:
            f.write(json.dumps(r) + "\n")
    print(f"Appended {len(new_recs)} pre-training predictions to {a.preds_out}", flush=True)


if __name__ == "__main__":
    main()
