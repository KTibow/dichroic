"""Seed-paired, song-clustered 3-window analysis for Stage 1 race (results/htd_v2/runs_race).

Matches results/ablation/analyze_v2.py methodology:
  - Pairs each 1024 child against race_1024_live_ctrl (same seed 48), and each 1536 child against race_1536_live_ctrl.
  - Also directly compares gn_highres vs gn_all (same seed 48) per band and pooled across bands.
  - Clusters the 3 prespecified windows (w0, wa, wb) by song first (df_song = 49 or 48).
  - Combines song-cluster SE with empirically estimated same-seed paired SD from results/ablation/analysis_v2.json (df=4)
    via Welch-Satterthwaite.
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
from scipy.stats import t as student_t

ROOT = "/home/kendell/Code/dichroic"
OUTLIER_SONG = "PR_-_Happy_Daze"
RUNS_DIR = os.path.join(ROOT, "results", "htd_v2", "runs_race")
ABL_V2 = os.path.join(ROOT, "results", "ablation", "analysis_v2.json")
OUT_JSON = os.path.join(ROOT, "results", "htd_v2", "race_analysis.json")


def welch_ci(mean: float, var_song: float, df_song: int, var_seed: float, df_seed: int, alpha: float = 0.05):
    var_tot = var_song + var_seed
    se = math.sqrt(max(var_tot, 1e-12))
    num = var_tot ** 2
    den = (var_song ** 2 / max(df_song, 1)) + (var_seed ** 2 / max(df_seed, 1)) if var_seed > 0 else (var_song ** 2 / max(df_song, 1))
    df_eff = max(1.0, num / max(den, 1e-15))
    t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df_eff))
    return se, df_eff, t_crit, mean - t_crit * se, mean + t_crit * se


def song_vec(summary: dict, windows: tuple[str, ...], songs: list[str]) -> np.ndarray:
    vals = []
    for s in songs:
        ws = []
        if "w0" in windows:
            ws.append(float(summary["musdb30_clips"][s]))
        if "wa" in windows and "win_a_clips" in summary:
            ws.append(float(summary["win_a_clips"][s]))
        if "wb" in windows and "win_b_clips" in summary:
            ws.append(float(summary["win_b_clips"][s]))
        vals.append(float(np.mean(ws)))
    return np.array(vals, dtype=np.float64)


def compare_pair(a_sum: dict, b_sum: dict, windows: tuple[str, ...], exclude: set[str], sd_seed: float, df_seed: int) -> dict:
    """Compute paired difference (a - b) and loss (b - a) with Welch-Satterthwaite 95% CI."""
    songs = sorted(k for k in a_sum["musdb30_clips"].keys() if k not in exclude)
    va = song_vec(a_sum, windows, songs)
    vb = song_vec(b_sum, windows, songs)
    d = va - vb
    delta = float(np.mean(d))
    var_song = float(np.var(d, ddof=1) / len(songs))
    var_seed = sd_seed ** 2
    se, df_eff, _, lo, hi = welch_ci(delta, var_song, len(songs) - 1, var_seed, df_seed)
    return {
        "a": a_sum["name"],
        "b": b_sum["name"],
        "a_step": a_sum["step"],
        "b_step": b_sum["step"],
        "a_mean": round(float(np.mean(va)), 4),
        "b_mean": round(float(np.mean(vb)), 4),
        "delta_a_minus_b": round(delta, 4),
        "loss_b_minus_a": round(-delta, 4),
        "delta_ci_lo": round(lo, 4),
        "delta_ci_hi": round(hi, 4),
        "loss_ci_lo": round(-hi, 4),
        "loss_ci_hi": round(-lo, 4),
        "se_song": round(math.sqrt(var_song), 4),
        "se_seed": round(sd_seed, 4),
        "se_total": round(se, 4),
        "df_eff": round(df_eff, 1),
        "n_songs": len(songs),
    }


def main():
    abl_v2 = json.load(open(ABL_V2))
    arms = {}
    hists = {}
    for d in sorted(os.listdir(RUNS_DIR)):
        sp = os.path.join(RUNS_DIR, d, "summary.json")
        if os.path.exists(sp):
            arms[d] = json.load(open(sp))
            hp = os.path.join(RUNS_DIR, d, "eval_history.jsonl")
            if os.path.exists(hp):
                hists[d] = [json.loads(l) for l in open(hp) if l.strip()]

    print(f"Loaded {len(arms)} Stage 1 race arms from {RUNS_DIR}")
    print("\n=== Step Trajectories (musdb30_49 / musdb30_50) ===")
    for name in sorted(arms):
        s = arms[name]
        pts = ", ".join(f"s{h['step']}:{h['musdb30_49']:.3f}({h['musdb30']:.3f})" for h in hists.get(name, []) if not h.get("final"))
        hd0 = s["musdb30_clips"][OUTLIER_SONG]
        sc_tag = "SCREENED_OUT" if s.get("screened_out") else "FINISHED"
        print(f"  {name:24s} [{sc_tag:12s} s{s['step']:4d}] | {pts} | final_49={s['musdb30_49']:.4f} 3win49={s.get('musdb30_3win_49')} hd_w0={hd0:+.2f}")

    views = [
        ("official_w0_50", ("w0",), set()),
        ("official_w0_49", ("w0",), {OUTLIER_SONG}),
        ("3win_50_clustered", ("w0", "wa", "wb"), set()),
        ("3win_49_clustered", ("w0", "wa", "wb"), {OUTLIER_SONG}),
    ]
    out = {"arms": {k: {kk: vv for kk, vv in v.items() if not kk.endswith("_clips")} for k, v in arms.items()}, "views": {}}

    for label, wins, excl in views:
        sd_seed = float(abl_v2[label]["sd_pair_seed"])
        df_seed = int(abl_v2[label]["df_pair_seed"])
        print(f"\n================ {label} (sd_pair_seed={sd_seed:.4f}, df={df_seed}) ================")
        rows = []
        for fam in ("1024", "1536"):
            ctrl = arms.get(f"race_{fam}_live_ctrl")
            if not ctrl:
                continue
            for suffix in ("gn_highres", "gn_all", "c3_256_D384"):
                cand = arms.get(f"race_{fam}_{suffix}")
                if not cand:
                    continue
                r = compare_pair(cand, ctrl, wins, excl, sd_seed, df_seed)
                r["family"] = fam
                r["comparison"] = f"{suffix}_vs_live"
                rows.append(r)
                print(
                    f"  [{fam}] {suffix:14s} vs live ({r['a_mean']:.4f} vs {r['b_mean']:.4f}): "
                    f"loss={r['loss_b_minus_a']:+.4f} 95%CI=[{r['loss_ci_lo']:+.3f}, {r['loss_ci_hi']:+.3f}] "
                    f"(SE_sng={r['se_song']:.3f}, SE_sd={r['se_seed']:.3f}, step={r['a_step']})"
                )
            # Direct gn_highres vs gn_all
            gh = arms.get(f"race_{fam}_gn_highres")
            ga = arms.get(f"race_{fam}_gn_all")
            if gh and ga:
                r = compare_pair(gh, ga, wins, excl, sd_seed, df_seed)
                r["family"] = fam
                r["comparison"] = "gn_highres_vs_gn_all"
                rows.append(r)
                print(
                    f"  [{fam}] gn_highres vs gn_all ({r['a_mean']:.4f} vs {r['b_mean']:.4f}): "
                    f"gain={r['delta_a_minus_b']:+.4f} 95%CI=[{r['delta_ci_lo']:+.3f}, {r['delta_ci_hi']:+.3f}]"
                )
        out["views"][label] = {"sd_pair_seed": sd_seed, "df_pair_seed": df_seed, "comparisons": rows}

    json.dump(out, open(OUT_JSON, "w"), indent=2)
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
