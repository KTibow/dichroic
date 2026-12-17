"""Task 3: Seed-paired, song-clustered analysis across official musdb30 (w0), 3-window (w0+wa+wb = 150 clips),
and 49-song diagnostic (excluding PR_-_Happy_Daze), comparing verdicts against the original analysis.json.

Methodology:
  - Seed-paired: every treatment arm in Round r is paired against its exact same-seed control
    (R1 -> r1_ctrl_s42, R2 -> r2_ctrl_s44, R3 -> r3_ctrl_s46), matching the shared crop/augmentation RNG.
  - Song-clustered: for 3-window evaluation (w0, wa, wb), the 3 windows within each song are averaged first
    into 50 song-level paired differences d_i, so variance across the 50 song clusters (df=49) never treats
    multiple windows from the same song as independent.
  - Seed noise: estimated directly from the 4 repeated treatment arms' same-seed paired differences
    (tpool1, tpool4, dec_no_bot2, ffn2x; df_seed = 4), plus cross-checked against all 6 controls.
  - Strict Rule 5 verdict: FREE only if 95% CI rules out loss > 0.10 dB; COSTS if 95% CI rules out 0 loss;
    GAINS if put-back 95% CI rules out 0 gain; otherwise COULDNT_TELL.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np
from scipy.stats import t as student_t

ROOT = "/home/kendell/Code/dichroic"
ABL = os.path.join(ROOT, "results", "ablation")
OUTLIER_SONG = "PR_-_Happy_Daze"
HTDEMUCS_MUSDB30 = 9.22


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def welch_ci(mean: float, var_song: float, df_song: int, var_seed: float, df_seed: int, alpha: float = 0.05):
    var_tot = var_song + var_seed
    se = math.sqrt(max(var_tot, 1e-12))
    num = var_tot ** 2
    den = (var_song ** 2 / max(df_song, 1)) + (var_seed ** 2 / max(df_seed, 1)) if var_seed > 0 else (var_song ** 2 / max(df_song, 1))
    df_eff = max(1.0, num / max(den, 1e-15))
    t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df_eff))
    return se, df_eff, t_crit, mean - t_crit * se, mean + t_crit * se


def build_song_scores(runs: list[dict], extra_map: dict[str, dict], windows: tuple[str, ...], exclude: set[str]):
    """Return {run_name: {song: mean_over_windows}} for the selected windows and song filter."""
    out = {}
    for r in runs:
        name = r["name"]
        ex = extra_map.get(name)
        songs = sorted(k for k in r["musdb30_clips"].keys() if k not in exclude)
        per_song = {}
        for s in songs:
            vals = []
            if "w0" in windows:
                vals.append(float(r["musdb30_clips"][s]))
            if "wa" in windows and ex is not None:
                vals.append(float(ex["win_a_clips"][s]))
            if "wb" in windows and ex is not None:
                vals.append(float(ex["win_b_clips"][s]))
            per_song[s] = float(np.mean(vals))
        out[name] = per_song
    return out


def analyze_view(label: str, runs: list[dict], extra_map: dict[str, dict], windows: tuple[str, ...], exclude: set[str]):
    scores = build_song_scores(runs, extra_map, windows, exclude)
    songs = sorted(next(iter(scores.values())).keys())
    n_songs = len(songs)

    # Index controls by (round, seed)
    ctrl_by_rs = {(r["round"], r["seed"]): r for r in runs if r["arm_key"] == "ctrl"}
    all_ctrls = [r for r in runs if r["arm_key"] == "ctrl"]
    ctrl_means = [float(np.mean([scores[c["name"]][s] for s in songs])) for c in all_ctrls]
    ctrl_sd = float(np.std(ctrl_means, ddof=1))

    # Build seed-paired per-song differences for every non-control run
    arm_runs: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        if r["arm_key"] == "ctrl":
            continue
        c = ctrl_by_rs[(r["round"], r["seed"])]
        a_vec = np.array([scores[r["name"]][s] for s in songs], dtype=np.float64)
        c_vec = np.array([scores[c["name"]][s] for s in songs], dtype=np.float64)
        d_vec = a_vec - c_vec
        arm_runs[r["arm_key"]].append({
            "round": r["round"],
            "name": r["name"],
            "seed": r["seed"],
            "kind": r["kind"],
            "ctrl_name": c["name"],
            "arm_mean": float(np.mean(a_vec)),
            "ctrl_mean": float(np.mean(c_vec)),
            "delta": float(np.mean(d_vec)),
            "d_vec": d_vec,
        })

    # Estimate same-seed paired seed-noise SD directly from replicated arms (tpool1, tpool4, dec_no_bot2, ffn2x)
    ss_pair, df_pair = 0.0, 0
    rep_info = []
    for k, items in sorted(arm_runs.items()):
        if len(items) >= 2:
            ds = [it["delta"] for it in items]
            mu = float(np.mean(ds))
            ss = sum((d - mu) ** 2 for d in ds)
            ss_pair += ss
            df_pair += len(ds) - 1
            rep_info.append((k, [round(d, 4) for d in ds], round(math.sqrt(ss / (len(ds) - 1)), 4)))
    var_pair_seed = ss_pair / df_pair if df_pair > 0 else 0.0
    sd_pair_seed = math.sqrt(var_pair_seed)

    rows = []
    for k, items in sorted(arm_runs.items()):
        m = len(items)
        mean_d_vec = np.mean([it["d_vec"] for it in items], axis=0)
        delta_mean = float(np.mean(mean_d_vec))
        var_song = float(np.var(mean_d_vec, ddof=1) / n_songs)
        var_seed = var_pair_seed / m
        se_tot, df_eff, t_crit, ci_lo, ci_hi = welch_ci(delta_mean, var_song, n_songs - 1, var_seed, max(df_pair, 1))
        loss = -delta_mean
        loss_lo, loss_hi = -ci_hi, -ci_lo  # 95% CI for loss

        kind = items[0]["kind"]
        if kind == "putback":
            if ci_lo > 0.0:
                verdict = "GAINS"
            elif ci_hi < 0.0:
                verdict = "HURTS"
            else:
                verdict = "COULDNT_TELL"
        else:
            if loss_hi < 0.10:
                verdict = "FREE"
            elif loss_lo > 0.0:
                verdict = "COSTS"
            else:
                verdict = "COULDNT_TELL"

        rows.append({
            "arm_key": k,
            "kind": kind,
            "n": m,
            "arm_mean": round(float(np.mean([it["arm_mean"] for it in items])), 4),
            "delta_db": round(delta_mean, 4),
            "loss_db": round(loss, 4),
            "loss_ci_lo": round(loss_lo, 4),
            "loss_ci_hi": round(loss_hi, 4),
            "se_song": round(math.sqrt(var_song), 4),
            "se_seed": round(math.sqrt(var_seed), 4),
            "se_total": round(se_tot, 4),
            "df_eff": round(df_eff, 1),
            "verdict": verdict,
            "per_run_deltas": [round(it["delta"], 4) for it in items],
        })

    # Partial pooling (James-Stein / empirical Bayes shrinkage across single-cut arms for prioritization ONLY)
    single_cuts = [r for r in rows if r["kind"] == "cut"]
    mu_g = float(np.mean([r["loss_db"] for r in single_cuts]))
    v_obs = float(np.var([r["loss_db"] for r in single_cuts], ddof=1))
    mean_v_err = float(np.mean([r["se_total"] ** 2 for r in single_cuts]))
    tau2 = max(0.0, v_obs - mean_v_err)
    for r in rows:
        if r["kind"] == "cut":
            w = tau2 / (tau2 + r["se_total"] ** 2) if (tau2 + r["se_total"] ** 2) > 0 else 0.0
            r["eb_loss_prio_only"] = round(w * r["loss_db"] + (1.0 - w) * mu_g, 4)

    return {
        "label": label,
        "windows": list(windows),
        "n_songs": n_songs,
        "excluded": sorted(exclude),
        "ctrl_means": [round(x, 4) for x in ctrl_means],
        "ctrl_grand_mean": round(float(np.mean(ctrl_means)), 4),
        "ctrl_sd": round(ctrl_sd, 4),
        "sd_pair_seed": round(sd_pair_seed, 4),
        "df_pair_seed": df_pair,
        "replicated_deltas": rep_info,
        "rows": sorted(rows, key=lambda x: x["loss_db"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(ABL, "runs.jsonl"))
    ap.add_argument("--extra", default=os.path.join(ABL, "extra_windows_scores.jsonl"))
    ap.add_argument("--old_analysis", default=os.path.join(ABL, "analysis.json"))
    ap.add_argument("--out", default=os.path.join(ABL, "analysis_v2.json"))
    a = ap.parse_args()

    runs = load_jsonl(a.runs)
    extra = load_jsonl(a.extra) if os.path.exists(a.extra) else []
    extra_map = {e["name"]: e for e in extra}
    old_an = json.load(open(a.old_analysis)) if os.path.exists(a.old_analysis) else None
    old_verdicts = {r["arm_key"]: (r["loss_db"], r["verdict"]) for r in old_an["rows"]} if old_an else {}

    views = [
        ("official_w0_50",    ("w0",),             set()),
        ("official_w0_49",    ("w0",),             {OUTLIER_SONG}),
    ]
    if len(extra_map) == len(runs):
        views.extend([
            ("3win_50_clustered", ("w0", "wa", "wb"), set()),
            ("3win_49_clustered", ("w0", "wa", "wb"), {OUTLIER_SONG}),
            ("new2win_50",        ("wa", "wb"),       set()),
            ("new2win_49",        ("wa", "wb"),       {OUTLIER_SONG}),
        ])

    results = {}
    for label, wins, excl in views:
        v = analyze_view(label, runs, extra_map, wins, excl)
        results[label] = v
        print(f"\n================ {label} (windows={wins}, n_songs={v['n_songs']}) ================")
        print(f"  Controls (n=6): mean={v['ctrl_grand_mean']:.4f} dB, SD={v['ctrl_sd']:.4f} dB | Same-seed paired SD={v['sd_pair_seed']:.4f} dB (df={v['df_pair_seed']})")
        print(f"  Replicated same-seed deltas: {v['replicated_deltas']}")
        hdr = f"  {'Arm':20s} {'n':>2s} {'Loss dB':>8s} {'95% CI (loss)':>18s} {'SE_sng/SE_sd':>13s} {'Verdict':>13s} {'Old->New':>20s}"
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for r in v["rows"]:
            ci_s = f"[{r['loss_ci_lo']:+.3f}, {r['loss_ci_hi']:+.3f}]"
            se_s = f"{r['se_song']:.3f}/{r['se_seed']:.3f}"
            ov = old_verdicts.get(r["arm_key"])
            chg = f"{ov[1]}->{r['verdict']}" if (ov and ov[1] != r["verdict"]) else "same"
            print(f"  {r['arm_key']:20s} {r['n']:2d} {r['loss_db']:+8.3f} {ci_s:>18s} {se_s:>13s} {r['verdict']:>13s} {chg:>20s}")

        # Additivity check on the 3 Round 3 pairs (seed-paired!)
        rmap = {r["arm_key"]: r for r in v["rows"]}
        print("  -- Pair Additivity Check (seed-paired) --")
        for pk, c1, c2 in [
            ("pair_tp4_ffn2x", "tpool4", "ffn2x"),
            ("pair_tp4_decbot2", "tpool4", "dec_no_bot2"),
            ("pair_ffn2x_decbot2", "ffn2x", "dec_no_bot2"),
        ]:
            # Also check exact same-seed (s46) sum for ffn2x + dec_no_bot2
            obs = rmap[pk]["loss_db"]
            add_mean = rmap[c1]["loss_db"] + rmap[c2]["loss_db"]
            extra_s46 = ""
            if pk == "pair_ffn2x_decbot2":
                s46_sum = (-rmap["ffn2x"]["per_run_deltas"][-1]) + (-rmap["dec_no_bot2"]["per_run_deltas"][-1])
                extra_s46 = f" | exact s46 sum={s46_sum:+.3f}"
            print(f"    {pk:20s} obs={obs:+.3f} vs sum_means={add_mean:+.3f} (diff={obs-add_mean:+.3f}){extra_s46}")

    # Also summarize PR_-_Happy_Daze across all 3 windows separately
    if len(extra_map) == len(runs):
        print("\n=== PR_-_Happy_Daze Separate Report (w0=95..125s, wa=48..78s, wb=80..110s) ===")
        for r in runs:
            if r["arm_key"] in ("ctrl", "ffn2x", "gn_fixed", "dec_none", "band_1536"):
                n = r["name"]
                w0 = r["musdb30_clips"][OUTLIER_SONG]
                wa = extra_map[n]["win_a_clips"][OUTLIER_SONG]
                wb = extra_map[n]["win_b_clips"][OUTLIER_SONG]
                print(f"  {n:20s} w0={w0:+6.2f} wa={wa:+6.2f} wb={wb:+6.2f} (3-win mean={(w0+wa+wb)/3:+6.2f})")

    json.dump(results, open(a.out, "w"), indent=2)
    print(f"\nSaved {a.out}")


if __name__ == "__main__":
    main()
