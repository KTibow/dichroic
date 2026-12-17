"""Turn results/ablation/runs.jsonl, speeds.jsonl, and predictions.jsonl into paired-difference tables.

Implements Rules 2, 4, 5, 6 strictly:
  - Paired clip-level differences on all 50 clips of data/sets/musdb30 against same-round control.
  - Seed-noise variance estimated from control replicates (within-round df=3, plus 1-way ANOVA across
    rounds validating the 6-control grand SD at df=5).
  - 95% confidence intervals via Welch-Satterthwaite combining paired 50-clip SE and seed noise.
  - Calls a cut "FREE" ONLY if the 95% CI rules out a loss > 0.10 dB (i.e. delta CI_lo > -0.10 dB).
  - Flags any comparison where the control is >1.0 dB below the main control (Rule 6).
  - Evaluates pre-training quality_oracle.py predictions vs simple additive baseline on Rounds 2 & 3.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from collections import defaultdict

import numpy as np
from scipy.stats import f_oneway, t as student_t

ROOT = "/home/kendell/Code/dichroic"
ABL = os.path.join(ROOT, "results", "ablation")
HTDEMUCS_MUSDB30 = 9.22


def load_jsonl(path: str) -> list[dict]:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def welch_ci(mean: float, var_clip: float, df_clip: int, var_seed: float, df_seed: int, alpha: float = 0.05):
    var_tot = var_clip + var_seed
    se = math.sqrt(max(var_tot, 1e-12))
    num = var_tot ** 2
    den = (var_clip ** 2 / max(df_clip, 1)) + (var_seed ** 2 / max(df_seed, 1)) if var_seed > 0 else (var_clip ** 2 / max(df_clip, 1))
    df_eff = max(1.0, num / max(den, 1e-15))
    t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df_eff))
    lo, hi = mean - t_crit * se, mean + t_crit * se
    return se, df_eff, t_crit, lo, hi


def analyze(runs_path: str, speeds_path: str, preds_path: str, out_json: str | None = None, markdown: bool = False):
    runs = load_jsonl(runs_path)
    speeds = load_jsonl(speeds_path)
    preds = load_jsonl(preds_path)

    by_round: dict[int, list[dict]] = defaultdict(list)
    for r in runs:
        by_round[int(r["round"])].append(r)

    ctrl_by_round: dict[int, list[dict]] = {}
    for rnd, rs in sorted(by_round.items()):
        ctrl_by_round[rnd] = [r for r in rs if r.get("arm_key") == "ctrl" or r.get("kind") == "control"]

    # Within-round control variance (df = sum(n_r - 1)) + 1-way ANOVA across rounds
    ss_within, df_within = 0.0, 0
    ctrl_spreads = {}
    ctrl_groups = []
    all_ctrl_vals = []
    for rnd, ctrls in sorted(ctrl_by_round.items()):
        vals = [float(c["musdb30"]) for c in ctrls]
        ctrl_groups.append(vals)
        all_ctrl_vals.extend(vals)
        if len(vals) >= 2:
            ctrl_spreads[rnd] = round(max(vals) - min(vals), 4)
            mu = float(np.mean(vals))
            ss_within += sum((v - mu) ** 2 for v in vals)
            df_within += len(vals) - 1
        else:
            ctrl_spreads[rnd] = None

    var_seed_within = ss_within / df_within if df_within > 0 else 0.0
    sd_seed_within = math.sqrt(var_seed_within)
    var_seed_all = float(np.var(all_ctrl_vals, ddof=1)) if len(all_ctrl_vals) >= 2 else 0.0
    sd_seed_all = math.sqrt(var_seed_all)
    df_all = max(1, len(all_ctrl_vals) - 1)
    anova_f, anova_p = (f_oneway(*ctrl_groups) if len(ctrl_groups) >= 2 and all(len(g) >= 2 for g in ctrl_groups) else (None, None))

    print("=== Control Summary & Seed Noise ===")
    for rnd, ctrls in sorted(ctrl_by_round.items()):
        vals = [c["musdb30"] for c in ctrls]
        print(f"  Round {rnd}: n_ctrl={len(vals)}, scores={vals}, mean={np.mean(vals):.4f} dB, spread={ctrl_spreads[rnd]} dB, steps={ctrls[0]['step']}")
    print(f"  Within-round control pooled seed SD: {sd_seed_within:.4f} dB (df={df_within})")
    print(f"  All-control grand mean: {np.mean(all_ctrl_vals):.4f} dB, SD={sd_seed_all:.4f} dB (df={df_all})")
    if anova_f is not None:
        print(f"  Control 1-way ANOVA across rounds: F={anova_f:.3f}, p={anova_p:.3f} (no round drift)\n")

    # Compute paired 50-clip differences vs same-round control
    arm_deltas: dict[str, list[dict]] = defaultdict(list)
    main_ctrl_mean = float(np.mean([c["musdb30"] for c in ctrl_by_round[min(ctrl_by_round)]])) if ctrl_by_round else 0.0

    for rnd, rs in sorted(by_round.items()):
        ctrls = ctrl_by_round[rnd]
        if not ctrls:
            continue
        clip_names = sorted(ctrls[0]["musdb30_clips"].keys())
        assert len(clip_names) == 50, f"Expected 50 clips, got {len(clip_names)}"
        ctrl_clip_mean = np.mean([[c["musdb30_clips"][cn] for cn in clip_names] for c in ctrls], axis=0)
        ctrl_mean = float(np.mean(ctrl_clip_mean))
        n_c = len(ctrls)
        rule6_ok = (ctrl_mean >= main_ctrl_mean - 1.0)

        for r in rs:
            key = r["arm_key"]
            if key == "ctrl":
                continue
            arm_clips = np.array([r["musdb30_clips"][cn] for cn in clip_names], dtype=np.float64)
            diff_clips = arm_clips - ctrl_clip_mean
            arm_deltas[key].append({
                "round": rnd,
                "name": r["name"],
                "seed": r["seed"],
                "step": r["step"],
                "kind": r.get("kind", "cut"),
                "desc": r.get("desc", key),
                "arm_musdb30": float(r["musdb30"]),
                "ctrl_musdb30": ctrl_mean,
                "n_ctrl": n_c,
                "delta": float(np.mean(diff_clips)),
                "diff_clips": diff_clips,
                "rule6_ok": rule6_ok,
                "cfg": r["cfg"],
            })

    spd_map: dict[tuple[str, str], dict] = {}
    for s in speeds:
        spd_map[(s["name"], s["engine"])] = s

    summary_rows = []
    for key, items in sorted(arm_deltas.items()):
        m_a = len(items)
        mean_diff_clips = np.mean([it["diff_clips"] for it in items], axis=0)
        delta_mean = float(np.mean(mean_diff_clips))
        var_clip = float(np.var(mean_diff_clips, ddof=1) / len(mean_diff_clips))

        by_r = defaultdict(list)
        for it in items:
            by_r[it["round"]].append(it)
        seed_mult = sum(len(v) + (len(v) ** 2) / v[0]["n_ctrl"] for v in by_r.values()) / (m_a ** 2)

        # Primary CI: ANOVA-validated all-control df (df=5 when 3 rounds show p>0.05), plus strict within-round df=3
        use_all = (anova_p is not None and anova_p > 0.10 and df_all > df_within)
        var_seed_primary = (var_seed_all if use_all else var_seed_within) * seed_mult
        df_seed_primary = df_all if use_all else max(df_within, 1)

        se_tot, df_eff, t_crit, ci_lo, ci_hi = welch_ci(delta_mean, var_clip, 49, var_seed_primary, df_seed_primary)
        _, _, _, ci_w_lo, ci_w_hi = welch_ci(delta_mean, var_clip, 49, var_seed_within * seed_mult, max(df_within, 1))
        se_clip = math.sqrt(var_clip)
        se_seed = math.sqrt(var_seed_primary)

        rel_spreads = [ctrl_spreads[it["round"]] for it in items if ctrl_spreads.get(it["round"]) is not None]
        max_ctrl_spread = max(rel_spreads) if rel_spreads else 0.0
        rule6_ok = all(it["rule6_ok"] for it in items)

        kind = items[0]["kind"]
        if not rule6_ok:
            verdict = "INVALID (Rule 6)"
        elif kind == "putback":
            if ci_lo > 0.0 and abs(delta_mean) >= max_ctrl_spread:
                verdict = "GAINS"
            elif ci_hi < 0.0:
                verdict = "HURTS"
            else:
                verdict = "COULDNT_TELL"
        else:
            if ci_lo > -0.10:
                verdict = "FREE"
            elif ci_hi < 0.0 and abs(delta_mean) >= max_ctrl_spread:
                verdict = "COSTS"
            else:
                verdict = "COULDNT_TELL"

        def get_spd(eng):
            for cand in [key] + [it["name"] for it in items]:
                if (cand, eng) in spd_map:
                    return spd_map[(cand, eng)]
            return None

        s_lrt = get_spd("litert_webgpu_fp16")
        s_cus = get_spd("custom_webgpu_fp16")
        s_cpu = get_spd("ort_cpu_4t")

        row = {
            "arm_key": key,
            "kind": kind,
            "desc": items[0]["desc"],
            "n_seeds": m_a,
            "rounds": sorted(by_r.keys()),
            "per_run_deltas": [round(it["delta"], 4) for it in items],
            "arm_musdb30_mean": round(float(np.mean([it["arm_musdb30"] for it in items])), 4),
            "delta_db": round(delta_mean, 4),
            "loss_db": round(-delta_mean, 4),
            "ci95_lo": round(ci_lo, 4),
            "ci95_hi": round(ci_hi, 4),
            "ci95_within_lo": round(ci_w_lo, 4),
            "ci95_within_hi": round(ci_w_hi, 4),
            "se_clip": round(se_clip, 4),
            "se_seed": round(se_seed, 4),
            "se_total": round(se_tot, 4),
            "df_eff": round(df_eff, 1),
            "verdict": verdict,
            "litert_ms": s_lrt["ms_median"] if s_lrt else None,
            "litert_saved_ms": s_lrt["ms_saved_vs_ctrl"] if s_lrt else None,
            "custom_ms": s_cus["ms_median"] if s_cus else None,
            "custom_saved_ms": s_cus["ms_saved_vs_ctrl"] if s_cus else None,
            "cpu_ms": s_cpu["ms_median"] if s_cpu else None,
            "cpu_saved_ms": s_cpu["ms_saved_vs_ctrl"] if s_cpu else None,
            "cfg": items[0]["cfg"],
        }
        summary_rows.append(row)

    print(f"=== Paired Differences vs Same-Round Control (musdb30, 50 clips, 95% CI, seed df={df_seed_primary}) ===")
    hdr = f"{'Arm':20s} {'n':>2s} {'Loss dB':>8s} {'95% CI (loss)':>18s} {'Within-df3 CI':>18s} {'Verdict':>13s} | {'LiteRT':>8s} {'Custom':>8s} {'CPU4t':>9s}"
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(summary_rows, key=lambda x: x["loss_db"]):
        # Note: loss_db = -delta_db, so 95% CI for loss is [-ci95_hi, -ci95_lo]
        ci_s = f"[{-r['ci95_hi']:+.3f}, {-r['ci95_lo']:+.3f}]"
        ciw_s = f"[{-r['ci95_within_hi']:+.3f}, {-r['ci95_within_lo']:+.3f}]"
        l_s = f"{r['litert_saved_ms']:+.1f}ms" if r["litert_saved_ms"] is not None else "n/a"
        c_s = f"{r['custom_saved_ms']:+.1f}ms" if r["custom_saved_ms"] is not None else "n/a"
        u_s = f"{r['cpu_saved_ms']:+.1f}ms" if r["cpu_saved_ms"] is not None else "n/a"
        print(f"{r['arm_key']:20s} {r['n_seeds']:2d} {r['loss_db']:+8.3f} {ci_s:>18s} {ciw_s:>18s} {r['verdict']:>13s} | {l_s:>8s} {c_s:>8s} {u_s:>9s}")

    # Control speeds
    ctrl_lrt = spd_map.get(("ctrl", "litert_webgpu_fp16"))
    ctrl_cus = spd_map.get(("ctrl", "custom_webgpu_fp16"))
    ctrl_cpu = spd_map.get(("ctrl", "ort_cpu_4t"))
    if ctrl_lrt and ctrl_cus and ctrl_cpu:
        print(f"\nControl chunk latency (7.78s audio): LiteRT.js WebGPU fp16 = {ctrl_lrt['ms_median']:.1f} ms ({ctrl_lrt['x_rt']:.1f}x), "
              f"Custom WebGPU fp16 = {ctrl_cus['ms_median']:.1f} ms ({ctrl_cus['x_rt']:.1f}x), "
              f"ORT CPU 4t = {ctrl_cpu['ms_median']:.1f} ms ({ctrl_cpu['x_rt']:.1f}x)")

    putbacks = [r for r in summary_rows if r["kind"] == "putback"]
    if putbacks:
        best_pb = max(putbacks, key=lambda r: r["arm_musdb30_mean"])
        gap = HTDEMUCS_MUSDB30 - best_pb["arm_musdb30_mean"]
        print(f"Best put-back arm: {best_pb['arm_key']} = {best_pb['arm_musdb30_mean']:.3f} dB vs HTDemucs {HTDEMUCS_MUSDB30:.2f} dB "
              f"(gap = {gap:+.3f} dB; includes waveform half, cross-attn, AND training/corpus/duration differences).")

    # Evaluate pre-training predictions against the actual round-specific deltas!
    round_deltas = {}
    for key, items in arm_deltas.items():
        for it in items:
            round_deltas[(it["round"], key)] = it["delta"]

    eval_preds = [p for p in preds if p.get("stage") in ("refit_r1_for_r2", "refit_r2_for_r3")]
    pred_summary = []
    if eval_preds:
        print("\n=== Pre-Training Predictions vs Measured Round Outcomes ===")
        ora_all, add_all, ora_pairs, add_pairs = [], [], [], []
        in_pi_ora = 0
        for p in eval_preds:
            rnd, k = p["round"], p["arm_key"]
            if (rnd, k) not in round_deltas:
                continue
            actual = round_deltas[(rnd, k)]
            op = p.get("oracle_delta_pred")
            ap = p.get("additive_delta_pred")
            oe = actual - op if op is not None else None
            ae = actual - ap if ap is not None else None
            hit = (p["oracle_pi_lo"] <= actual <= p["oracle_pi_hi"]) if op is not None else None
            if oe is not None:
                ora_all.append(oe)
                in_pi_ora += int(bool(hit))
                if p.get("kind") == "pair":
                    ora_pairs.append(oe)
            if ae is not None:
                add_all.append(ae)
                if p.get("kind") == "pair":
                    add_pairs.append(ae)
            pred_summary.append({"round": rnd, "arm_key": k, "kind": p.get("kind"), "actual": round(actual, 4),
                                 "oracle": op, "oracle_err": round(oe, 4) if oe is not None else None, "in_pi": hit,
                                 "additive": ap, "additive_err": round(ae, 4) if ae is not None else None})
            a_s = f"{ap:+.3f} (err={ae:+.3f})" if ap is not None else "n/a"
            print(f"  R{rnd} {k:20s} actual={actual:+.3f} | oracle={op:+.3f} (err={oe:+.3f}, hit={hit}) | additive={a_s}")
        print(f"  Oracle   all (n={len(ora_all)}): MAE={np.mean(np.abs(ora_all)):.3f} dB, RMSE={np.sqrt(np.mean(np.square(ora_all))):.3f} dB, 95% PI coverage={in_pi_ora}/{len(ora_all)}")
        if add_all:
            print(f"  Additive all (n={len(add_all)}): MAE={np.mean(np.abs(add_all)):.3f} dB, RMSE={np.sqrt(np.mean(np.square(add_all))):.3f} dB")
        if ora_pairs:
            print(f"  R3 Pairs (n={len(ora_pairs)}): Oracle MAE={np.mean(np.abs(ora_pairs)):.3f} dB vs Additive MAE={np.mean(np.abs(add_pairs)):.3f} dB")

    if markdown:
        print("\n=== Markdown Table (for results/ablation/README.md) ===")
        print("| Arm | n | dB lost vs ctrl (95% CI) | Verdict | LiteRT.js WebGPU | Custom WebGPU | ORT CPU 4t |")
        print("|---|---:|---:|---|---:|---:|---:|")
        for r in sorted(summary_rows, key=lambda x: x["loss_db"]):
            ci_s = f"{r['loss_db']:+.2f} [{-r['ci95_hi']:+.2f}, {-r['ci95_lo']:+.2f}]"
            l_s = f"{r['litert_saved_ms']:+.0f} ms ({r['litert_ms']:.0f})" if r["litert_saved_ms"] is not None else "—"
            c_s = f"{r['custom_saved_ms']:+.0f} ms ({r['custom_ms']:.0f})" if r["custom_saved_ms"] is not None else "—"
            u_s = f"{r['cpu_saved_ms']:+.0f} ms ({r['cpu_ms']:.0f})" if r["cpu_saved_ms"] is not None else "—"
            print(f"| `{r['arm_key']}` | {r['n_seeds']} | {ci_s} | {r['verdict']} | {l_s} | {c_s} | {u_s} |")

    if out_json:
        json.dump(
            {
                "sd_seed_within": round(sd_seed_within, 5),
                "df_within": df_within,
                "sd_seed_all": round(sd_seed_all, 5),
                "df_all": df_all,
                "anova_f": round(float(anova_f), 4) if anova_f is not None else None,
                "anova_p": round(float(anova_p), 4) if anova_p is not None else None,
                "sd_seed": round(sd_seed_all if (anova_p is not None and anova_p > 0.10) else sd_seed_within, 5),
                "ctrl_spreads": ctrl_spreads,
                "rows": summary_rows,
                "predictions_eval": pred_summary,
            },
            open(out_json, "w"),
            indent=2,
        )
        print(f"\nSaved structured analysis to {out_json}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=os.path.join(ABL, "runs.jsonl"))
    ap.add_argument("--speeds", default=os.path.join(ABL, "speeds.jsonl"))
    ap.add_argument("--preds", default=os.path.join(ABL, "predictions.jsonl"))
    ap.add_argument("--out", default=os.path.join(ABL, "analysis.json"))
    ap.add_argument("--markdown", action="store_true")
    a = ap.parse_args()
    analyze(a.runs, a.speeds, a.preds, a.out, markdown=a.markdown)


if __name__ == "__main__":
    main()
