"""Prepare Round 3 plan, init checkpoints, refit quality_oracle.py on R1+R2 measurements (n=11 distinct arms),
and commit Round 3 pre-training predictions (both oracle and additive baseline, with 95% PIs) to predictions.jsonl
BEFORE renting Round 3. Strictly < 2.2 GB RAM.
"""
from __future__ import annotations

import gc
import json
import math
import os
import resource
import sys
import time

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.stats import t as student_t

ROOT = "/home/kendell/Code/dichroic"
sys.path.insert(0, ROOT)
from htd.arch import HtdConfig, SpectralHTDemucsVoc
from htd.ablation_prep_r1 import make_ctrl
from htd.ablation_oracle_r2 import compute_ctrl_features
from htd.quality_oracle import TEACHER_CACHE, init_student_sliced, load_teacher, select_indices

ABL = os.path.join(ROOT, "results", "ablation")
INITS_R3 = os.path.join(ABL, "inits_r3")
PLAN_R3 = os.path.join(ABL, "plan_r3.json")
PRED_OUT = os.path.join(ABL, "predictions.jsonl")
R2_ANALYSIS = os.path.join(ABL, "analysis_r2.json")
FIT_R2_OUT = os.path.join(ABL, "oracle_fit_r2.json")


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def build_sliced_init(name: str, cfg: HtdConfig, out_path: str):
    """Direct slice from 04573f0d with importance-selected FFN units (for any cfg with t_hidden_scale != 4.0)."""
    cache = torch.load(TEACHER_CACHE, map_location="cpu", weights_only=False)
    tk = load_teacher(cfg.dim_f)
    idx = select_indices(tk, cfg, cache)
    s = init_student_sliced(tk, cfg, idx)
    pm = round(sum(p.numel() for p in s.parameters()) / 1e6, 3)
    torch.save({"cfg": cfg.to_dict(), "model": s.state_dict(), "source": "04573f0d-f3cf25b2.th", "method": "direct_slice_ffn_importance"}, out_path)
    print(f"[INIT] {name:24s} params={pm:.3f}M -> {out_path}", flush=True)
    del tk, s, cache, idx
    gc.collect()


def main():
    torch.set_num_threads(4)
    os.makedirs(INITS_R3, exist_ok=True)

    # 1. Define Round 3 Plan (8 GPUs, all dim_f=1024, same 4400 steps, bs=6, SONGS=1800)
    cfg_tp4_ffn2x = make_ctrl(tpool=4, t_hidden_scale=2.0)
    cfg_tp4_decbot2 = make_ctrl(tpool=4, dconv_dec=("full", "full", "none", "none"))
    cfg_ffn2x_decbot2 = make_ctrl(t_hidden_scale=2.0, dconv_dec=("full", "full", "none", "none"))
    cfg_ffn2x = make_ctrl(t_hidden_scale=2.0)

    # Build direct-sliced FFN2x inits (reusing importance indices from 04573f0d)
    build_sliced_init("r3_ffn2x", cfg_ffn2x, os.path.join(INITS_R3, "r3_ffn2x.pt"))
    build_sliced_init("r3_pair_tp4_ffn2x", cfg_tp4_ffn2x, os.path.join(INITS_R3, "r3_pair_tp4_ffn2x.pt"))
    build_sliced_init("r3_pair_ffn2x_decbot2", cfg_ffn2x_decbot2, os.path.join(INITS_R3, "r3_pair_ffn2x_decbot2.pt"))

    R3_JOBS = [
        ("r3_ctrl_s46",           0, 46, "ctrl",              "control", "Control seed 46 (Round 3 control replicate 1)",                         make_ctrl(),                                           "direct:inits/04573f0d-f3cf25b2.th", None),
        ("r3_ctrl_s47",           1, 47, "ctrl",              "control", "Control seed 47 (Round 3 control replicate 2)",                         make_ctrl(),                                           "direct:inits/04573f0d-f3cf25b2.th", None),
        ("r3_tpool1_s46",         2, 46, "tpool1",            "putback", "2nd seed for tpool=1 (R1 was +0.009 dB; confirm tpool=2 is free)",      make_ctrl(tpool=1),                                    "direct:inits/04573f0d-f3cf25b2.th", ["tpool1"]),
        ("r3_dec_no_bot2_s46",    3, 46, "dec_no_bot2",       "cut",     "2nd seed for dec_no_bot2 (R2 was -0.117 dB; borderline)",               make_ctrl(dconv_dec=("full", "full", "none", "none")), "direct:inits/04573f0d-f3cf25b2.th", ["dec_no_bot2"]),
        ("r3_ffn2x_s46",          4, 46, "ffn2x",             "cut",     "2nd seed for FFN 2x (R2 was -0.148 dB; borderline)",                    cfg_ffn2x,                                             "inits/r3_ffn2x.pt",                 ["ffn2x"]),
        ("r3_pair_tp4_ffn2x",     5, 46, "pair_tp4_ffn2x",    "pair",    "Pair: tpool=4 + FFN 2x (test transformer cut additivity)",              cfg_tp4_ffn2x,                                         "inits/r3_pair_tp4_ffn2x.pt",        ["tpool4", "ffn2x"]),
        ("r3_pair_tp4_decbot2",   6, 46, "pair_tp4_decbot2",  "pair",    "Pair: tpool=4 + dec_no_bot2 (test cross-module additivity)",            cfg_tp4_decbot2,                                       "direct:inits/04573f0d-f3cf25b2.th", ["tpool4", "dec_no_bot2"]),
        ("r3_pair_ffn2x_decbot2", 7, 46, "pair_ffn2x_decbot2","pair",    "Pair: FFN 2x + dec_no_bot2 (complete 3x3 cheapest-cut pair design)",    cfg_ffn2x_decbot2,                                     "inits/r3_pair_ffn2x_decbot2.pt",    ["ffn2x", "dec_no_bot2"]),
    ]

    jobs = []
    for name, gpu, seed, arm_key, kind, desc, cfg, init_spec, comps in R3_JOBS:
        j = {
            "gpu": gpu, "name": name, "arm_key": arm_key, "seed": seed,
            "kind": kind, "desc": desc, "cfg": cfg.to_dict(), "init": init_spec,
        }
        if comps:
            j["components"] = comps
        jobs.append(j)

    plan = {
        "round": 3,
        "teacher": "inits/vocft_t512.onnx",
        "defaults": {"bs": 6, "lr": 3e-4, "p_remix": 0.35},
        "jobs": jobs,
    }
    json.dump(plan, open(PLAN_R3, "w"), indent=2)
    print(f"Wrote {PLAN_R3}", flush=True)

    # 2. Compute ctrl-referenced structural SNR for the 3 new pair configs (all others already cached!)
    an2 = json.load(open(R2_ANALYSIS))
    r12_rows = an2["rows"]
    r12_by_key = {r["arm_key"]: r for r in r12_rows}

    all_cfgs = [(r["arm_key"], r["cfg"]) for r in r12_rows] + [(j["arm_key"], j["cfg"]) for j in jobs if j["kind"] != "control"]
    db = compute_ctrl_features(all_cfgs)
    ck_key = lambda c: json.dumps(c, sort_keys=True)

    # 3. Refit quality_oracle.py on ALL R1+R2 measurements!
    #    Band term fitted on K in {768, 1024, 1536, 2048} (now 4 distinct K values -> fit both c_b and p_b!)
    #    Struct term fitted on all 7 K=1024 cuts: dec_none, dec_no_top2, dec_no_bot2, enc_d1, tpool4, ffn2x, gn_fixed
    eb_ctrl = float(db["band_energy"]["1024"])
    band_keys = ["band_768", "band_1536", "fullband_2048"]
    eb_arr = np.array([float(db["band_energy"][str(r12_by_key[k]["cfg"]["dim_f"])]) for k in band_keys], dtype=np.float64)
    yb_arr = np.array([r12_by_key[k]["delta_db"] for k in band_keys], dtype=np.float64)

    def loss_b(pr):
        cb, pb = pr
        if cb < 0 or pb < 0.1 or pb > 2.0:
            return 1e9
        pred = -cb * (np.power(eb_arr, pb) - (eb_ctrl ** pb))
        return float(np.mean((pred - yb_arr) ** 2))

    best_b = None
    for x0 in ([3.0, 0.5], [10.0, 0.7], [50.0, 1.0], [1.5, 0.3]):
        rb = minimize(loss_b, x0, method="Nelder-Mead", options={"maxiter": 5000})
        if best_b is None or rb.fun < best_b.fun:
            best_b = rb
    c_b, p_b = float(best_b.x[0]), float(best_b.x[1])

    cut_keys = ["dec_none", "dec_no_top2", "dec_no_bot2", "enc_d1", "tpool4", "ffn2x", "gn_fixed"]
    ew_arr, ys_arr = [], []
    for k in cut_keys:
        snr = db["configs"][ck_key(r12_by_key[k]["cfg"])]["snr_struct_ctrl"]
        ew = 0.0 if snr > 25.0 else 10.0 ** (-max(-20.0, snr) / 10.0)
        ew_arr.append(ew)
        ys_arr.append(r12_by_key[k]["delta_db"])
    ew_arr = np.array(ew_arr)
    ys_arr = np.array(ys_arr)

    def loss_s(pr):
        cs, ps = pr
        if cs < 0 or ps < 0.05 or ps > 2.0:
            return 1e9
        return float(np.mean((-cs * np.power(ew_arr, ps) - ys_arr) ** 2))

    best_s = None
    for x0 in ([1.0, 0.4], [0.5, 0.3], [2.0, 0.6], [0.3, 0.2]):
        rs = minimize(loss_s, x0, method="Nelder-Mead", options={"maxiter": 5000})
        if best_s is None or rs.fun < best_s.fun:
            best_s = rs
    c_s, p_s = float(best_s.x[0]), float(best_s.x[1])
    yhat_s = -c_s * np.power(ew_arr, p_s)
    train_rms_s = math.sqrt(float(np.mean((yhat_s - ys_arr) ** 2)))

    loo_s = []
    for i in range(len(ys_arr)):
        m = np.arange(len(ys_arr)) != i
        def li(pr):
            cs, ps = pr
            if cs < 0 or ps < 0.05 or ps > 2.0:
                return 1e9
            return float(np.mean((-cs * np.power(ew_arr[m], ps) - ys_arr[m]) ** 2))
        ri = minimize(li, [c_s, p_s], method="Nelder-Mead", options={"maxiter": 3000})
        loo_s.append(-ri.x[0] * (ew_arr[i] ** ri.x[1]) - ys_arr[i])
    loo_rms_s = math.sqrt(float(np.mean(np.square(loo_s))))
    sigma_res = max(train_rms_s * math.sqrt(len(ys_arr) / max(len(ys_arr) - 2, 1)), loo_rms_s, 0.08)

    fit_info = {
        "stage": "refit_r2_for_r3",
        "c_band": round(c_b, 5),
        "p_band": round(p_b, 5),
        "eb_ctrl": eb_ctrl,
        "c_struct": round(c_s, 5),
        "p_struct": round(p_s, 5),
        "train_rms_struct": round(train_rms_s, 4),
        "loo_rms_struct": round(loo_rms_s, 4),
        "sigma_res": round(sigma_res, 4),
        "sd_seed_r12": an2["sd_seed"],
        "r12_cut_fit": [
            {"arm_key": k, "snr_struct_ctrl": db["configs"][ck_key(r12_by_key[k]["cfg"])]["snr_struct_ctrl"],
             "actual": round(float(y), 4), "pred": round(float(yh), 4)}
            for k, y, yh in zip(cut_keys, ys_arr, yhat_s)
        ],
    }
    json.dump(fit_info, open(FIT_R2_OUT, "w"), indent=2)
    print("\n=== Refitted Oracle (R1+R2 -> R3) ===")
    print(json.dumps(fit_info, indent=2), flush=True)

    # 4. Commit Round 3 pre-training predictions (oracle AND additive!) to predictions.jsonl BEFORE renting!
    existing = [json.loads(l) for l in open(PRED_OUT) if l.strip()] if os.path.exists(PRED_OUT) else []
    existing = [r for r in existing if r.get("stage") != "refit_r2_for_r3"]

    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    sd_seed = an2["sd_seed"]
    var_tot = sigma_res ** 2 + (sd_seed ** 2) * (1.0 + 0.5)
    t_crit = float(student_t.ppf(0.975, max(len(ys_arr) - 2, 2)))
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
        # Note: for tpool1 (put-back, better temporal resolution than ctrl), snr_struct_ctrl = 26.2 dB -> ew = 0 -> pred = 0.0
        pred = -c_b * ((eb ** p_b) - (eb_ctrl ** p_b)) - c_s * (ew ** p_s)

        comps = j.get("components", [])
        add_pred = round(sum(r12_by_key[c]["delta_db"] for c in comps), 4)
        # Additive 95% PI combining component SEs + fresh run seed noise
        var_add = sum(r12_by_key[c]["se_total"] ** 2 for c in comps) + (sd_seed ** 2) * 1.5
        half_add = float(student_t.ppf(0.975, 4)) * math.sqrt(var_add)

        rec = {
            "round": 3,
            "stage": "refit_r2_for_r3",
            "timestamp": ts,
            "arm_key": k,
            "name": j["name"],
            "kind": j["kind"],
            "components": comps,
            "cfg": j["cfg"],
            "snr_struct_ctrl": snr,
            "band_energy": eb,
            "oracle_delta_pred": round(float(pred), 4),
            "oracle_pi_lo": round(float(pred - half_pi), 4),
            "oracle_pi_hi": round(float(pred + half_pi), 4),
            "additive_delta_pred": add_pred,
            "additive_pi_lo": round(float(add_pred - half_add), 4),
            "additive_pi_hi": round(float(add_pred + half_add), 4),
            "oracle_fit_params": {k2: fit_info[k2] for k2 in ("c_band", "p_band", "c_struct", "p_struct", "loo_rms_struct")},
        }
        recs.append(rec)
        print(
            f"  [PRED R3] {k:20s} snr={snr:6.2f} dB | oracle={rec['oracle_delta_pred']:+.3f} [{rec['oracle_pi_lo']:+.3f},{rec['oracle_pi_hi']:+.3f}]"
            f" | additive={rec['additive_delta_pred']:+.3f} [{rec['additive_pi_lo']:+.3f},{rec['additive_pi_hi']:+.3f}]",
            flush=True,
        )

    with open(PRED_OUT, "w") as f:
        for r in existing + recs:
            f.write(json.dumps(r) + "\n")
    print(f"Committed {len(recs)} Round 3 pre-training predictions to {PRED_OUT} (peak RSS={rss_mb():.0f} MB)", flush=True)


if __name__ == "__main__":
    main()
