"""Task 4: Verify non-1024 oracle bug fix AND blind-compare oracle variants against simple baselines
(last_observed_delta, worse_component, additive, early_delta) holding out whole families and whole rounds.

Uses Task 3's seed-paired targets (both 3-window 50-song clustered and 49-song diagnostic) so comparisons
aren't distorted by PR_-_Happy_Daze or unpaired controls. Strictly blind: all oracle parameters are refitted
ONLY on the training fold. Only keep a change that wins.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.stats import spearmanr

ROOT = "/home/kendell/Code/dichroic"
sys.path.insert(0, ROOT)
from htd.ablation_prep_r1 import make_ctrl
from htd.ablation_oracle_r2 import compute_ctrl_features

ABL = os.path.join(ROOT, "results", "ablation")
RUNS_IN = os.path.join(ABL, "runs.jsonl")
AN2_IN = os.path.join(ABL, "analysis_v2.json")
FEAT_IN = os.path.join(ABL, "oracle_features_ctrl.json")
OUT_JSON = os.path.join(ABL, "oracle_blind_eval.json")

FAMILIES = {
    "fullband_2048": "band",
    "band_1536": "band",
    "band_768": "band",
    "dec_none": "decoder_dconv",
    "dec_no_top2": "decoder_dconv",
    "dec_no_bot2": "decoder_dconv",
    "enc_d1": "encoder_dconv",
    "tpool1": "transformer",
    "tpool4": "transformer",
    "ffn2x": "transformer",
    "gn_fixed": "norm_folding",
    "pair_tp4_ffn2x": "pairs",
    "pair_tp4_decbot2": "pairs",
    "pair_ffn2x_decbot2": "pairs",
}

PAIR_COMPS = {
    "pair_tp4_ffn2x": ("tpool4", "ffn2x"),
    "pair_tp4_decbot2": ("tpool4", "dec_no_bot2"),
    "pair_ffn2x_decbot2": ("ffn2x", "dec_no_bot2"),
}


def ck_key(c: dict) -> str:
    return json.dumps(c, sort_keys=True)


def ew_of(snr: float) -> float:
    return 0.0 if snr > 25.0 else 10.0 ** (-max(-20.0, snr) / 10.0)


def fit_predict_powerlaw(train_items: list[dict], test_items: list[dict], eb_ctrl: float, gn_term: bool = False):
    """Oracle v1 (power-law E_w^p) and v3 (with optional gn_fixed fine-tune recovery factor)."""
    eb_tr = np.array([it["eb"] for it in train_items], dtype=np.float64)
    ew_tr = np.array([it["ew"] for it in train_items], dtype=np.float64)
    gn_tr = np.array([1.0 if it["is_gn"] else 0.0 for it in train_items], dtype=np.float64)
    y_tr = np.array([it["delta"] for it in train_items], dtype=np.float64)

    has_band = len(set(it["dim_f"] for it in train_items)) >= 2
    has_band3 = len(set(it["dim_f"] for it in train_items)) >= 3
    has_gn = gn_term and any(it["is_gn"] for it in train_items)

    def pred_fn(pr, eb, ew, gn):
        cb, pb, cs, ps, g_scale = pr
        b_term = -cb * (np.power(eb, pb) - (eb_ctrl ** pb)) if has_band else 0.0
        s_term = -cs * np.power(ew, ps) * (1.0 - g_scale * gn)
        return b_term + s_term

    def loss(pr):
        cb, pb, cs, ps, gs = pr
        if cb < 0 or pb < 0.15 or pb > 1.5 or cs < 0 or ps < 0.05 or ps > 1.5 or gs < 0.0 or gs > 0.85:
            return 1e9
        if not has_band3 and abs(pb - 0.5) > 1e-6:
            return 1e9
        if not has_gn and abs(gs) > 1e-6:
            return 1e9
        return float(np.mean((pred_fn(pr, eb_tr, ew_tr, gn_tr) - y_tr) ** 2))

    best = None
    for cs0, ps0 in ((0.5, 0.3), (1.0, 0.5), (1.8, 0.55), (0.3, 0.2)):
        for cb0, pb0 in ([(8.0, 0.7), (3.0, 0.5)] if has_band3 else [(3.0, 0.5)]):
            x0 = [cb0, pb0, cs0, ps0, 0.4 if has_gn else 0.0]
            # Lock pb or gs when not identifiable
            def obj(z):
                if has_band3 and has_gn:
                    pr = z
                elif has_band3 and not has_gn:
                    pr = [z[0], z[1], z[2], z[3], 0.0]
                elif not has_band3 and has_gn:
                    pr = [z[0], 0.5, z[1], z[2], z[3]]
                else:
                    pr = [z[0], 0.5, z[1], z[2], 0.0]
                return loss(pr)

            z0 = [cb0, pb0, cs0, ps0, 0.4] if (has_band3 and has_gn) else (
                [cb0, pb0, cs0, ps0] if has_band3 else (
                    [cb0, cs0, ps0, 0.4] if has_gn else [cb0, cs0, ps0]
                )
            )
            res = minimize(obj, z0, method="Nelder-Mead", options={"maxiter": 4000})
            if best is None or res.fun < best.fun:
                best = res
    z = best.x
    if has_band3 and has_gn:
        pr = [float(z[0]), float(z[1]), float(z[2]), float(z[3]), float(z[4])]
    elif has_band3 and not has_gn:
        pr = [float(z[0]), float(z[1]), float(z[2]), float(z[3]), 0.0]
    elif not has_band3 and has_gn:
        pr = [float(z[0]), 0.5, float(z[1]), float(z[2]), float(z[3])]
    else:
        pr = [float(z[0]), 0.5, float(z[1]), float(z[2]), 0.0]

    out = []
    for it in test_items:
        p = float(pred_fn(pr, np.array([it["eb"]]), np.array([it["ew"]]), np.array([1.0 if it["is_gn"] else 0.0]))[0])
        out.append(p)
    return out, pr


def fit_predict_logsnr(train_items: list[dict], test_items: list[dict], eb_ctrl: float):
    """Oracle v2: linear in structural SNR deficit max(0, 26 - snr) + band sqrt energy."""
    eb_tr = np.array([it["eb"] for it in train_items], dtype=np.float64)
    def_tr = np.array([max(0.0, 26.0 - min(it["snr"], 26.0)) for it in train_items], dtype=np.float64)
    y_tr = np.array([it["delta"] for it in train_items], dtype=np.float64)
    has_band = len(set(it["dim_f"] for it in train_items)) >= 2

    def loss(pr):
        cb, pb, a_s = pr
        if cb < 0 or pb < 0.15 or pb > 1.5 or a_s < 0:
            return 1e9
        b_term = -cb * (np.power(eb_tr, pb) - (eb_ctrl ** pb)) if has_band else 0.0
        return float(np.mean((b_term - a_s * def_tr - y_tr) ** 2))

    best = None
    for x0 in ([8.0, 0.7, 0.025], [3.0, 0.5, 0.02], [12.0, 0.8, 0.015]):
        res = minimize(loss, x0, method="Nelder-Mead", options={"maxiter": 4000})
        if best is None or res.fun < best.fun:
            best = res
    cb, pb, a_s = [float(x) for x in best.x]
    out = []
    for it in test_items:
        b_term = -cb * ((it["eb"] ** pb) - (eb_ctrl ** pb)) if has_band else 0.0
        out.append(float(b_term - a_s * max(0.0, 26.0 - min(it["snr"], 26.0))))
    return out, [cb, pb, a_s]


def metrics(actuals: list[float], preds: list[float]) -> dict:
    a = np.array(actuals, dtype=np.float64)
    p = np.array(preds, dtype=np.float64)
    err = p - a
    sp = float(spearmanr(a, p).statistic) if len(a) >= 3 and np.std(p) > 1e-9 else None
    return {
        "n": len(a),
        "mae": round(float(np.mean(np.abs(err))), 4),
        "rmse": round(float(np.sqrt(np.mean(err ** 2))), 4),
        "bias": round(float(np.mean(err)), 4),
        "spearman": round(sp, 3) if sp is not None else None,
    }


def main():
    # 1. Verify non-1024 bug fix on 4 real non-1024 cut configs (streaming 1 clip at a time!)
    test_non1024 = [
        ("test_1536_gn_fixed",  make_ctrl(dim_f=1536, dconv_enc=("gn_fixed",)*4, dconv_dec=("gn_fixed",)*4).to_dict()),
        ("test_1536_dec_none",  make_ctrl(dim_f=1536, dconv_dec=("none",)*4).to_dict()),
        ("test_1536_c3_256",    make_ctrl(dim_f=1536, chs=(48, 96, 192, 256)).to_dict()),
        ("test_768_fast_gn",    make_ctrl(dim_f=768, dconv_enc=("gn_fixed",)*4, dconv_dec=("gn_fixed",)*4, tpool=4, t_hidden_scale=2.0).to_dict()),
    ]
    print("=== Verifying Non-1024 Bug Fix (same-K trained parent structural SNR) ===")
    db = compute_ctrl_features(test_non1024, force_recompute_non1024=True)
    bugfix_checks = {}
    for n, c in test_non1024:
        snr = db["configs"][ck_key(c)]["snr_struct_ctrl"]
        assert snr < 30.0, f"BUG STILL PRESENT: {n} got snr={snr}"
        bugfix_checks[n] = snr
        print(f"  VERIFIED {n:22s}: snr_struct_sameK = {snr:6.2f} dB (NOT 99.0!)")

    # 2. Load clean seed-paired targets from Task 3 (both 3win_50_clustered and 3win_49_clustered)
    runs = [json.loads(l) for l in open(RUNS_IN) if l.strip()]
    an2 = json.load(open(AN2_IN))
    eb_ctrl = float(db["band_energy"]["1024"])

    # Compute step-1100 early seed-paired deltas for every run (from checkpoints in runs.jsonl!)
    ctrl_1100 = {}
    for r in runs:
        if r["arm_key"] == "ctrl":
            c11 = next(c["musdb30"] for c in r["checkpoints"] if c["step"] == 1100)
            ctrl_1100[(r["round"], r["seed"])] = c11

    early_delta_by_run = {}
    for r in runs:
        if r["arm_key"] == "ctrl":
            continue
        c11 = next(c["musdb30"] for c in r["checkpoints"] if c["step"] == 1100)
        early_delta_by_run[r["name"]] = c11 - ctrl_1100[(r["round"], r["seed"])]

    cfg_by_key = {r["arm_key"]: r["cfg"] for r in runs if r["arm_key"] != "ctrl"}

    out_all = {"bugfix_checks": bugfix_checks, "views": {}}

    for view_name in ("3win_50_clustered", "3win_49_clustered", "official_w0_50"):
        if view_name not in an2:
            continue
        v = an2[view_name]
        rows = v["rows"]

        # Build per-arm items (14 distinct arms) and per-round items (18 individual non-ctrl runs)
        arm_items = []
        for r in rows:
            k = r["arm_key"]
            c = cfg_by_key[k]
            snr = db["configs"][ck_key(c)]["snr_struct_ctrl"]
            # Average early 1100-step delta across seeds of this arm
            matching_runs = [rn["name"] for rn in runs if rn["arm_key"] == k]
            ed = float(np.mean([early_delta_by_run[n] for n in matching_runs]))
            arm_items.append({
                "arm_key": k,
                "family": FAMILIES[k],
                "kind": r["kind"],
                "dim_f": c["dim_f"],
                "eb": float(db["band_energy"][str(c["dim_f"])]),
                "snr": snr,
                "ew": ew_of(snr),
                "is_gn": ("gn_fixed" in c["dconv_enc"] or "gn_fixed" in c["dconv_dec"]),
                "delta": r["delta_db"],
                "early_delta": ed,
            })

        # Per-round run items (using exact round-specific seed-paired deltas!)
        by_key = {it["arm_key"]: it for it in arm_items}
        # Reconstruct per-run delta from analysis_v2 `per_run_deltas`
        run_items = []
        for r_row in rows:
            k = r_row["arm_key"]
            matching = [rn for rn in runs if rn["arm_key"] == k]
            for rn, dval in zip(matching, r_row["per_run_deltas"]):
                it = dict(by_key[k])
                it.update({"round": rn["round"], "name": rn["name"], "delta": dval, "early_delta": early_delta_by_run[rn["name"]]})
                run_items.append(it)

        print(f"\n================ BLIND ORACLE COMPARISON: {view_name} ================")

        # --- PROTOCOL A: Prospective Round Holdout (Train R1 -> Test R2; Train R1+R2 -> Test R3) ---
        r1 = [x for x in run_items if x["round"] == 1]
        r2 = [x for x in run_items if x["round"] == 2]
        r3 = [x for x in run_items if x["round"] == 3]

        p_v1_r2, _ = fit_predict_powerlaw(r1, r2, eb_ctrl, gn_term=False)
        p_v2_r2, _ = fit_predict_logsnr(r1, r2, eb_ctrl)
        p_v1_r3, _ = fit_predict_powerlaw(r1 + r2, r3, eb_ctrl, gn_term=False)
        p_v2_r3, _ = fit_predict_logsnr(r1 + r2, r3, eb_ctrl)
        p_v3_r3, _ = fit_predict_powerlaw(r1 + r2, r3, eb_ctrl, gn_term=True)

        # Baselines on R2+R3 (and specifically on R3 pairs & R3 repeats)
        # Train lookup for R2 = R1; for R3 = R1+R2
        r1_map = {x["arm_key"]: x["delta"] for x in r1}
        r12_map = {}
        for x in r1 + r2:
            r12_map.setdefault(x["arm_key"], []).append(x["delta"])
        r12_last = {k: vs[-1] for k, vs in r12_map.items()}
        r12_mean = {k: float(np.mean(vs)) for k, vs in r12_map.items()}

        r3_pairs_idx = [i for i, x in enumerate(r3) if x["arm_key"] in PAIR_COMPS]
        r3_reps_idx = [i for i, x in enumerate(r3) if x["arm_key"] not in PAIR_COMPS]

        # Build baseline predictions on R3 pairs (where additive and worse_component are defined)
        y_r2 = [x["delta"] for x in r2]
        y_r3 = [x["delta"] for x in r3]
        y_r3_pairs = [r3[i]["delta"] for i in r3_pairs_idx]
        y_r3_reps = [r3[i]["delta"] for i in r3_reps_idx]

        # Additive & worse_component on R3 pairs (using R1+R2 mean of components)
        add_pairs = [r12_mean[PAIR_COMPS[r3[i]["arm_key"]][0]] + r12_mean[PAIR_COMPS[r3[i]["arm_key"]][1]] for i in r3_pairs_idx]
        wc_pairs = [min(r12_mean[PAIR_COMPS[r3[i]["arm_key"]][0]], r12_mean[PAIR_COMPS[r3[i]["arm_key"]][1]]) for i in r3_pairs_idx]
        ed_r2 = [x["early_delta"] for x in r2]
        ed_r3 = [x["early_delta"] for x in r3]
        ed_pairs = [r3[i]["early_delta"] for i in r3_pairs_idx]
        last_reps = [r12_last[r3[i]["arm_key"]] for i in r3_reps_idx]

        # Also check last_observed_delta (fallback = training mean for unseen) across ALL R2+R3
        tr1_mean = float(np.mean([x["delta"] for x in r1]))
        tr12_mean = float(np.mean([x["delta"] for x in r1 + r2]))
        last_r2_all = [r1_map.get(x["arm_key"], tr1_mean) for x in r2]
        last_r3_all = [r12_last.get(x["arm_key"], tr12_mean) for x in r3]

        round_res = {
            "R2_all_n6": {
                "oracle_v1_powerlaw": metrics(y_r2, p_v1_r2),
                "oracle_v2_logsnr": metrics(y_r2, p_v2_r2),
                "early_delta_1100": metrics(y_r2, ed_r2),
                "last_obs_or_mean": metrics(y_r2, last_r2_all),
            },
            "R3_all_n6": {
                "oracle_v1_powerlaw": metrics(y_r3, p_v1_r3),
                "oracle_v2_logsnr": metrics(y_r3, p_v2_r3),
                "oracle_v3_gn_aware": metrics(y_r3, p_v3_r3),
                "early_delta_1100": metrics(y_r3, ed_r3),
                "last_obs_or_mean": metrics(y_r3, last_r3_all),
            },
            "R3_pairs_n3": {
                "oracle_v1_powerlaw": metrics(y_r3_pairs, [p_v1_r3[i] for i in r3_pairs_idx]),
                "oracle_v2_logsnr": metrics(y_r3_pairs, [p_v2_r3[i] for i in r3_pairs_idx]),
                "oracle_v3_gn_aware": metrics(y_r3_pairs, [p_v3_r3[i] for i in r3_pairs_idx]),
                "worse_component": metrics(y_r3_pairs, wc_pairs),
                "additive": metrics(y_r3_pairs, add_pairs),
                "early_delta_1100": metrics(y_r3_pairs, ed_pairs),
            },
            "R3_repeats_n3": {
                "oracle_v1_powerlaw": metrics(y_r3_reps, [p_v1_r3[i] for i in r3_reps_idx]),
                "last_observed_delta": metrics(y_r3_reps, last_reps),
                "early_delta_1100": metrics(y_r3_reps, [r3[i]["early_delta"] for i in r3_reps_idx]),
            },
        }

        print("  -- Protocol A: Prospective Round Holdout --")
        for split, tbl in round_res.items():
            print(f"  [{split}]")
            for mname, mv in tbl.items():
                print(f"    {mname:22s} MAE={mv['mae']:.4f}  RMSE={mv['rmse']:.4f}  bias={mv['bias']:+.4f}  spearman={mv['spearman']}")

        # --- PROTOCOL B: Leave-One-Family-Out (hold out each of 6 families in turn, refit on other 5) ---
        lofo_y, lofo_v1, lofo_v2, lofo_v3, lofo_ed, lofo_mean = [], [], [], [], [], []
        per_fam = {}
        for fam in sorted(set(FAMILIES.values())):
            tr = [x for x in arm_items if x["family"] != fam]
            te = [x for x in arm_items if x["family"] == fam]
            pv1, _ = fit_predict_powerlaw(tr, te, eb_ctrl, gn_term=False)
            pv2, _ = fit_predict_logsnr(tr, te, eb_ctrl)
            pv3, _ = fit_predict_powerlaw(tr, te, eb_ctrl, gn_term=True)
            tr_m = float(np.mean([x["delta"] for x in tr]))
            yt = [x["delta"] for x in te]
            ed = [x["early_delta"] for x in te]
            pm = [tr_m for _ in te]
            per_fam[fam] = {
                "arms": [x["arm_key"] for x in te],
                "actual": [round(x, 4) for x in yt],
                "v1_mae": metrics(yt, pv1)["mae"],
                "v2_mae": metrics(yt, pv2)["mae"],
                "v3_mae": metrics(yt, pv3)["mae"],
                "early_mae": metrics(yt, ed)["mae"],
                "const_mae": metrics(yt, pm)["mae"],
            }
            # Exclude band family from structural-only aggregate check too, but report ALL 14 first!
            lofo_y.extend(yt); lofo_v1.extend(pv1); lofo_v2.extend(pv2); lofo_v3.extend(pv3); lofo_ed.extend(ed); lofo_mean.extend(pm)

        lofo_all = {
            "oracle_v1_powerlaw": metrics(lofo_y, lofo_v1),
            "oracle_v2_logsnr": metrics(lofo_y, lofo_v2),
            "oracle_v3_gn_aware": metrics(lofo_y, lofo_v3),
            "early_delta_1100": metrics(lofo_y, lofo_ed),
            "train_mean_const": metrics(lofo_y, lofo_mean),
        }
        print("  -- Protocol B: Leave-One-Family-Out (all 14 arms across 6 held-out families) --")
        for mname, mv in lofo_all.items():
            print(f"    {mname:22s} MAE={mv['mae']:.4f}  RMSE={mv['rmse']:.4f}  spearman={mv['spearman']}")
        for fam, fv in per_fam.items():
            print(f"    fam={fam:14s} (n={len(fv['arms'])}) v1={fv['v1_mae']:.3f} v2={fv['v2_mae']:.3f} v3={fv['v3_mae']:.3f} early={fv['early_mae']:.3f} const={fv['const_mae']:.3f}")

        out_all["views"][view_name] = {"round_holdout": round_res, "lofo_all": lofo_all, "lofo_per_family": per_fam}

    json.dump(out_all, open(OUT_JSON, "w"), indent=2)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
