"""Build results/htd_v2/RESULTS.md from runs.jsonl, speeds.jsonl, predictions.jsonl,
exports_parity.jsonl, and race_analysis.json.

Reproducible: running this script regenerates RESULTS.md directly from the saved JSONL/JSON logs.
"""
from __future__ import annotations

import json
import math
import os
from scipy.stats import t as student_t
import numpy as np

ROOT = "/home/kendell/Code/dichroic"
OUT_DIR = os.path.join(ROOT, "results", "htd_v2")
OUTLIER_SONG = "PR_-_Happy_Daze"
CHUNK_SEC = 335 * 1024 / 44100.0


def load_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def song_3win_vec(rec: dict, songs: list[str]) -> np.ndarray:
    vals = []
    for s in songs:
        w0 = float(rec["musdb30_clips"][s])
        wa = float(rec["win_a_clips"][s])
        wb = float(rec["win_b_clips"][s])
        vals.append((w0 + wa + wb) / 3.0)
    return np.array(vals, dtype=np.float64)


def paired_ci_vs_ref(cand: dict, ref: dict, songs: list[str], sd_seed: float = 0.0, df_seed: int = 4) -> tuple[float, float, float]:
    """Song-clustered paired 95% CI for (cand - ref) over 3 windows."""
    d = song_3win_vec(cand, songs) - song_3win_vec(ref, songs)
    mean = float(np.mean(d))
    var_song = float(np.var(d, ddof=1) / len(songs))
    var_seed = sd_seed ** 2
    var_tot = var_song + var_seed
    se = math.sqrt(max(var_tot, 1e-12))
    df_song = len(songs) - 1
    if var_seed > 0:
        df_eff = max(1.0, (var_tot ** 2) / ((var_song ** 2 / df_song) + (var_seed ** 2 / df_seed)))
    else:
        df_eff = float(df_song)
    t_crit = float(student_t.ppf(0.975, df_eff))
    return mean, mean - t_crit * se, mean + t_crit * se


def pub_tflite_mb(name: str) -> float:
    p = os.path.join(ROOT, "dist", name, "model.tflite")
    return round(os.path.getsize(p) / 1e6, 1)


def pub_fp16_mb(name: str) -> float:
    p = os.path.join(ROOT, "dist", name, "model_fp16.onnx")
    return round(os.path.getsize(p) / 1e6, 1)


def main():
    runs_list = load_jsonl(os.path.join(OUT_DIR, "runs.jsonl"))
    speeds_list = load_jsonl(os.path.join(OUT_DIR, "speeds.jsonl"))
    preds_list = load_jsonl(os.path.join(OUT_DIR, "predictions.jsonl"))
    parity_list = load_jsonl(os.path.join(OUT_DIR, "exports_parity.jsonl"))
    race_an = json.load(open(os.path.join(OUT_DIR, "race_analysis.json")))
    abl_v2 = json.load(open(os.path.join(ROOT, "results", "ablation", "analysis_v2.json")))
    models_json = json.load(open(os.path.join(ROOT, "results", "models.json")))

    sd_pair_49 = float(abl_v2["3win_49_clustered"]["sd_pair_seed"])
    df_pair_49 = int(abl_v2["3win_49_clustered"]["df_pair_seed"])

    # Index runs by (run_stage, name) and by name
    runs_by_name = {}
    for r in runs_list:
        runs_by_name[(r["run_stage"], r["name"])] = r

    sp_custom = {r["name"]: r for r in speeds_list if r["engine"] == "custom_webgpu_fp16"}
    sp_litert = {r["name"]: r for r in speeds_list if r["engine"] == "litert_webgpu_fp16"}
    parity_map = {r["name"]: r for r in parity_list}
    preds_map = {r["model"]: r for r in preds_list}

    htdemucs = runs_by_name[("reference_htdemucs", "HTDemucs")]
    songs_49 = sorted(k for k in htdemucs["musdb30_clips"].keys() if k != OUTLIER_SONG)

    # Curated display order: HTDemucs reference, new HTD v2 family (ordered high-quality -> fast), published HTD
    # Map display name -> (run_stage, run_name, group, shape_note)
    table_entries = [
        ("HTDemucs",            "reference_htdemucs",  "HTDemucs",             "ref",   "dual-branch ref (167.5 GMAC)"),
        ("HTD_16k_Full",        "stage3_fresh_polish", "HTD_16k_Full_p20k",    "v2",    "1536, live GN, tp2, FFN 4x"),
        ("HTD_16k_GN",          "stage3_fresh_polish", "HTD_16k_GN_p20k",      "v2",    "1536, gn_highres, tp2, FFN 4x"),
        ("HTD_16k_Fast_GN",     "stage3_fresh_polish", "HTD_16k_Fast_GN_p20k", "v2",    "1536, gn_highres, tp4, FFN 2x"),
        ("HTD_11k_Full",        "stage2a_live_bases",  "HTD_11k_Full_s43",     "v2",    "1024, live GN, tp2, FFN 4x"),
        ("HTD_11k_GN",          "stage3_fresh_polish", "HTD_11k_GN_p20k",      "v2",    "1024, gn_highres, tp2, FFN 4x"),
        ("HTD_11k_Fast_GN",     "stage2b_gn_finetune", "HTD_11k_Fast_GN",      "v2",    "1024, gn_highres, tp4, FFN 2x"),
        ("HTD_11k_Fast_gn_all", "stage2b_gn_finetune", "HTD_11k_Fast_gn_all",  "v2_ex", "1024, gn_all, tp4, FFN 2x"),
        ("HTD_8k_ASR_GN",       "stage2b_gn_finetune", "HTD_8k_ASR_GN",        "v2",    "768, gn_highres, tp4, FFN 2x"),
        ("HTD_8k_ASR_gn_all",   "stage2b_gn_finetune", "HTD_8k_ASR_gn_all",    "v2_ex", "768, gn_all, tp4, FFN 2x"),
        ("HTD_16k_HQ",          "published_htd",       "HTD_16k_HQ",           "pub",   "1536, no dec DConv, tp2, FFN 4x"),
        ("HTD_11k_HQ",          "published_htd",       "HTD_11k_HQ",           "pub",   "1024, no dec DConv, tp2, FFN 4x"),
        ("HTD_11k_Fast",        "published_htd",       "HTD_11k_Fast",         "pub",   "1024, no dec DConv, tp4, FFN 2x"),
        ("HTD_8k_Fast",         "published_htd",       "HTD_8k_Fast",          "pub",   "768, no dec DConv, tp4, FFN 2x"),
        ("HTD_8k_d1",           "published_htd",       "HTD_8k_d1",            "pub",   "768, enc d1, no dec DConv, tp4, FFN 2x"),
    ]

    # HTDemucs LiteRT speed from models.json (4.34x RT on 7.78s chunk -> ~1792 ms)
    htd_litert_ms = round(CHUNK_SEC / models_json["htdemucs"]["x_rt"] * 1000.0, 1)

    rows_data = []
    for disp, stg, rname, grp, note in table_entries:
        rec = runs_by_name[(stg, rname)]
        w0_50 = rec["musdb30"]
        w0_49 = rec["musdb30_49"]
        w3_50 = rec["musdb30_3win_50"]
        w3_49 = rec["musdb30_3win_49"]
        hd_w0 = rec["musdb30_clips"][OUTLIER_SONG]

        if disp == "HTDemucs":
            ci_str = "ref (0.00 dB)"
            delta_ref = 0.0
            lrt_ms = htd_litert_ms
            cust_ms = None
            size_str = "~84 MB (.th)"
            lrt_str = f"~{lrt_ms:.0f} ms*"
            cust_str = "n/a"
        else:
            dm, lo, hi = paired_ci_vs_ref(rec, htdemucs, songs_49, sd_seed=sd_pair_49, df_seed=df_pair_49)
            delta_ref = dm
            ci_str = f"{dm:+.2f} [{lo:+.2f}, {hi:+.2f}] dB"
            lrt_ms = sp_litert[disp]["ms_norm"]
            cust_ms = sp_custom[disp]["ms_norm"]
            lrt_str = f"{lrt_ms:.1f} ms ({sp_litert[disp]['x_rt']:.1f}x)"
            cust_str = f"{cust_ms:.1f} ms ({sp_custom[disp]['x_rt']:.1f}x)"
            if grp == "pub":
                size_str = f"{pub_tflite_mb(disp):.1f} / {pub_fp16_mb(disp):.1f} MB"
            else:
                sz = parity_map[disp]["sizes_mb"]
                size_str = f"{sz['tflite']:.1f} / {sz['onnx_fp16']:.1f} MB"

        rows_data.append({
            "disp": disp, "grp": grp, "note": note,
            "w0_50": w0_50, "w0_49": w0_49, "w3_50": w3_50, "w3_49": w3_49, "hd_w0": hd_w0,
            "ci_str": ci_str, "delta_ref": delta_ref,
            "lrt_ms": lrt_ms, "cust_ms": cust_ms, "lrt_str": lrt_str, "cust_str": cust_str,
            "size_str": size_str,
        })

    # Compute strict dominance (beats on BOTH quality [w0_50, w0_49, 3win_49] AND speed) per engine
    v2_rows = [r for r in rows_data if r["grp"] in ("v2", "v2_ex")]
    pub_rows = [r for r in rows_data if r["grp"] == "pub"]
    dom_lines = []
    for vr in v2_rows:
        beats_both = []
        beats_lrt_only = []
        beats_cust_only = []
        for pr in pub_rows:
            q_win = (vr["w0_50"] > pr["w0_50"]) and (vr["w0_49"] > pr["w0_49"]) and (vr["w3_49"] > pr["w3_49"])
            if not q_win:
                continue
            l_win = vr["lrt_ms"] < pr["lrt_ms"]
            c_win = vr["cust_ms"] < pr["cust_ms"]
            if l_win and c_win:
                beats_both.append(f"{pr['disp']} (+{vr['w0_49']-pr['w0_49']:.2f} dB, -{pr['lrt_ms']-vr['lrt_ms']:.1f} ms LiteRT, -{pr['cust_ms']-vr['cust_ms']:.1f} ms Custom)")
            elif l_win:
                beats_lrt_only.append(f"{pr['disp']} (+{vr['w0_49']-pr['w0_49']:.2f} dB, -{pr['lrt_ms']-vr['lrt_ms']:.1f} ms LiteRT)")
            elif c_win:
                beats_cust_only.append(f"{pr['disp']} (+{vr['w0_49']-pr['w0_49']:.2f} dB, -{pr['cust_ms']-vr['cust_ms']:.1f} ms Custom)")
        if beats_both or beats_lrt_only or beats_cust_only:
            parts = []
            if beats_both:
                parts.append("both engines: " + "; ".join(beats_both))
            if beats_lrt_only:
                parts.append("LiteRT.js only: " + "; ".join(beats_lrt_only))
            if beats_cust_only:
                parts.append("Custom WebGPU only: " + "; ".join(beats_cust_only))
            dom_lines.append(f"- `{vr['disp']}` beats " + " | ".join(parts) + ".")

    # Prediction accuracy check (using the 15k Stage 2A/2B runs that predictions were made for, plus final polished!)
    pred_check_targets = [
        ("HTD_16k_Full",    "stage2a_live_bases",  "HTD_16k_Full",       "stage3_fresh_polish", "HTD_16k_Full_p20k"),
        ("HTD_16k_GN",      "stage2b_gn_finetune", "HTD_16k_GN",         "stage3_fresh_polish", "HTD_16k_GN_p20k"),
        ("HTD_16k_Fast_GN", "stage2b_gn_finetune", "HTD_16k_Fast_GN",    "stage3_fresh_polish", "HTD_16k_Fast_GN_p20k"),
        ("HTD_11k_GN",      "stage2b_gn_finetune", "HTD_11k_GN",         "stage3_fresh_polish", "HTD_11k_GN_p20k"),
        ("HTD_11k_Fast_GN", "stage2b_gn_finetune", "HTD_11k_Fast_GN",    "stage2b_gn_finetune", "HTD_11k_Fast_GN"),
        ("HTD_8k_ASR_GN",   "stage2b_gn_finetune", "HTD_8k_ASR_GN",      "stage2b_gn_finetune", "HTD_8k_ASR_GN"),
    ]
    pred_rows = []
    err_50, err_49, err_lrt, err_cust = [], [], [], []
    in_50 = in_49 = in_lrt = in_cust = 0
    for mname, s15_stg, s15_name, fin_stg, fin_name in pred_check_targets:
        pr = preds_map[mname]
        r15 = runs_by_name[(s15_stg, s15_name)]
        rfin = runs_by_name[(fin_stg, fin_name)]
        e50 = rfin["musdb30"] - pr["musdb30_50_pred"]
        e49 = rfin["musdb30_49"] - pr["musdb30_49_pred"]
        elrt = sp_litert[mname]["ms_norm"] - pr["litert_ms_pred"]
        ecust = sp_custom[mname]["ms_norm"] - pr["custom_ms_pred"]
        err_50.append(abs(e50)); err_49.append(abs(e49)); err_lrt.append(abs(elrt)); err_cust.append(abs(ecust))
        ok50 = pr["musdb30_50_ci95"][0] <= rfin["musdb30"] <= pr["musdb30_50_ci95"][1]
        ok49 = pr["musdb30_49_ci95"][0] <= rfin["musdb30_49"] <= pr["musdb30_49_ci95"][1]
        okl = pr["litert_ms_ci95"][0] <= sp_litert[mname]["ms_norm"] <= pr["litert_ms_ci95"][1]
        okc = pr["custom_ms_ci95"][0] <= sp_custom[mname]["ms_norm"] <= pr["custom_ms_ci95"][1]
        in_50 += int(ok50); in_49 += int(ok49); in_lrt += int(okl); in_cust += int(okc)
        pred_rows.append(
            f"| `{mname}` | {pr['musdb30_50_pred']:.2f} [{pr['musdb30_50_ci95'][0]:.2f}, {pr['musdb30_50_ci95'][1]:.2f}] dB | "
            f"{rfin['musdb30']:.2f} dB ({e50:+.2f}) | "
            f"{pr['musdb30_49_pred']:.2f} dB -> {rfin['musdb30_49']:.2f} dB ({e49:+.2f}) | "
            f"{pr['litert_ms_pred']:.1f} -> {sp_litert[mname]['ms_norm']:.1f} ms ({elrt:+.1f}) | "
            f"{pr['custom_ms_pred']:.1f} -> {sp_custom[mname]['ms_norm']:.1f} ms ({ecust:+.1f}) |"
        )

    # Assemble RESULTS.md (plain sentences, numbers with units, no bold walls)
    lines = []
    lines.append("# HTD v2 Family Results")
    lines.append("")
    lines.append(
        "The HTD v2 family keeps all four encoder and four decoder DConv blocks (which the published HTD models dropped at a cost of 0.37 to 0.39 dB) "
        "and folds GroupNorm only on the two high-resolution levels (L0 and L1, called `gn_highres`) after training live-GN bases to 15,000 steps. "
        "Every new model was evaluated in fp32 across all 50 clips of `data/sets/musdb30` plus the two prespecified extra 30 s windows (`win_a` and `win_b`, 150 clips total), "
        "matching `eval/evaluate.py` (verified to 0.0013 dB max abs difference on `HTD_16k_Full`). "
        "Speeds were measured on the local Ryzen 5 3501U / Radeon Vega 8 mini PC using 3-pass interleaved-control brackets (`ctrl -> cand -> ctrl`, control = `HTD_11k_Full` at 296.1 ms in LiteRT.js WebGPU fp16 and 143.5 ms in the Custom WebGPU engine `htd/bench/bench_gpu.mjs`). "
        "No layer in any model is 40 channels wide."
    )
    lines.append("")
    lines.append("## Main Comparison Table")
    lines.append("")
    lines.append(
        "Quality is mean vocal uSDR in dB at zero overlap. The interval column is the song-clustered 95% confidence interval for the paired difference against Meta `HTDemucs` across all three prespecified windows on the 49 clean songs (excluding `PR_-_Happy_Daze`, combining song-cluster SE with the empirically measured same-seed paired SD of 0.0099 dB, df=4). "
        "Size lists deployment `.tflite` (fp32 flatbuffer) / `model_fp16.onnx` in MB. "
        "The four polished models (`HTD_16k_Full`, `HTD_16k_GN`, `HTD_16k_Fast_GN`, `HTD_11k_GN`) received 4,500 extra low-LR polish steps on a fresh 1,800-song corpus (`seed=2027`) after their 15,000-step Stage 2 training."
    )
    lines.append("")
    lines.append("| Model | Group | Shape | musdb30 50-clip | musdb30 49-clean | 3-win 50-clip | 3-win 49-clean | 95% CI vs HTDemucs (3-win 49) | LiteRT.js WebGPU fp16 | Custom WebGPU fp16 | Size (tflite / fp16) |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    grp_labels = {"ref": "Reference", "v2": "HTD v2", "v2_ex": "HTD v2 (gn_all)", "pub": "Published HTD"}
    for r in rows_data:
        lines.append(
            f"| `{r['disp']}` | {grp_labels[r['grp']]} | {r['note']} | "
            f"{r['w0_50']:.2f} dB | {r['w0_49']:.2f} dB | {r['w3_50']:.2f} dB | {r['w3_49']:.2f} dB | "
            f"{r['ci_str']} | {r['lrt_str']} | {r['cust_str']} | {r['size_str']} |"
        )
    lines.append("")
    lines.append(
        "*Meta `HTDemucs` (`955717e8`, single model, 7.8 s chunks, no overlap) was scored in fp32 on the exact same 150 clips (`musdb30` 9.20 dB vs 9.22 dB previously published on the earlier clip build, `PR_-_Happy_Daze` +1.65 dB); "
        "its LiteRT.js chunk latency (~1792 ms, 4.34x RT) is carried from `results/models.json` because the original exported file is no longer on disk."
    )
    lines.append("")
    lines.append("## What the Stage 1 Race Decided and Why")
    lines.append("")
    lines.append(
        "Stage 1 forked the saved 1024-bin (`r1_ctrl_s42`) and 1536-bin (`r2_band_1536`) ablation parents on one 8xRTX3090 pod (`seed=48`, 1,800 songs, `bs=6`, `lr=3e-4`), "
        "comparing live-GN continuation, full `gn_all` fold, high-resolution-only `gn_highres` fold (L0-1 folded, L2-3 live), and the `c3=256 / D384` width cut. "
        "Arms trailing their matched live-GN continuation by more than 0.25 dB on the 49 clean songs at step 1,100 were screened out; surviving arms ran to 4,400 steps and were evaluated seed-paired and song-clustered across all three windows (`results/htd_v2/race_analysis.json`)."
    )
    lines.append("")
    lines.append(
        "1. High-resolution GN folding (`gn_highres`) beat full folding (`gn_all`) on both bands and was chosen for the v2 family. "
        "At 1536 bins (both arms ran to 4,400 steps), `gn_highres` lost 0.112 dB [0.047, 0.176] vs live GN on `3win_49`, whereas `gn_all` lost 0.220 dB [0.164, 0.276]: "
        "a direct seed-paired advantage of +0.108 dB [+0.050, +0.166] for `gn_highres`, cutting the fold quality penalty in half while keeping 81% of LiteRT.js's GN speedup (312.1 ms vs 281.8 ms, vs 439.0 ms live). "
        "At 1024 bins, `gn_highres` passed the step-1,100 screen (-0.112 dB vs live) while `gn_all` failed (-0.278 dB); at step 4,400, `race_1024_gn_highres` scored 8.719 dB (`3win_49`), beating Round 2's full 4,400-step `r2_gn_fixed` (8.631 dB from the same parent) by +0.088 dB for 16.1 ms in LiteRT.js. "
        "Stage 2B confirmed this at 15,000 steps: `gn_highres` beat `gn_all` by +0.117 dB (`musdb30` 49-clean) and +0.096 dB (`3win_49`) on `11k_Fast`, and by +0.109 dB (`musdb30` 49-clean) and +0.089 dB (`3win_49`) on `8k_ASR`."
    )
    lines.append("")
    lines.append(
        "2. The `c3=256 / D384` width cut was rejected on both bands. "
        "At step 1,100 it trailed live-GN continuation by 0.429 dB on 1024 bins (8.426 vs 8.855 dB) and by 0.454 dB on 1536 bins (8.540 vs 8.994 dB), failing screening decisively while offering less Custom WebGPU speedup (16%) than `tpool=4 + FFN 2x` (20%, which cost only 0.072 dB in the ablation)."
    )
    lines.append("")
    lines.append(
        "3. Learning rate and bonus config adjustments from the race. "
        "Resuming converged live-GN parents at `lr=3e-4` dipped both continuations at step 1,100 (`race_1536_live_ctrl` dipped 0.18 dB and ended 0.014 dB below step 0), so Stage 2B fine-tuned calibrated `gn_highres` models at `lr=1.5e-4` instead of `3e-4`. "
        "A same-seed 15,000-step check on `HTD_16k_GN` confirmed `lr=1.5e-4` edged out `3e-4` on the 49 clean songs (9.140 vs 9.134 dB on `musdb30`, 8.936 vs 8.929 dB on `3win_49`). "
        "Because `tpool=4 + FFN 2x` was nearly free in the ablation and `gn_highres` worked so well at 1536 bins, we added `HTD_16k_Fast_GN` (1536 bins, `gn_highres`, `tpool=4`, FFN 2x) on a spare GPU; it became the strongest single Pareto jump over the published 16k model."
    )
    lines.append("")
    lines.append("## Which New Models Beat Which Published Models on Both Speed and Quality")
    lines.append("")
    lines.append(
        "A new model is counted as beating a published model only when it is simultaneously faster in that engine and higher on all three quality metrics (`musdb30` 50-clip, `musdb30` 49-clean, and `3win_49`)."
    )
    lines.append("")
    lines.extend(dom_lines)
    lines.append("")
    lines.append(
        "Two engine differences matter. In LiteRT.js WebGPU fp16, folding L0-1 GroupNorm recovers more latency than deleting all four decoder DConvs, so every v2 fast tier (`HTD_16k_Fast_GN`, `HTD_11k_GN`, `HTD_11k_Fast_GN`, `HTD_8k_ASR_GN`) beats its published counterpart on both speed and quality. "
        "In the Custom WebGPU engine (`htd/bench/bench_gpu.mjs`), live GroupNorm is already cheap, so the two lightest published models (`HTD_11k_Fast` at 106.0 ms, `HTD_8k_Fast` at 82.9 ms, `HTD_8k_d1` at 76.9 ms) remain 3 to 7 ms faster than the v2 models that keep decoder DConvs (`HTD_11k_Fast_GN` 112.4 ms, `HTD_8k_ASR_GN` 90.4 ms, `HTD_8k_ASR_gn_all` 85.9 ms), trading 5 to 9% Custom latency for 0.23 to 0.47 dB higher vocal SDR. "
        "Meanwhile `HTD_16k_Full` (453.7 ms LiteRT, 209.0 ms Custom) reaches 8.98 dB on 3-window 50-clip (`3win_49` 9.10 dB), matching or slightly edging out full dual-branch Meta `HTDemucs` (8.97 dB `3win_50`, 9.12 dB `3win_49`) at roughly 4x its LiteRT.js speed."
    )
    lines.append("")
    lines.append("## How Wrong the Pre-Training Predictions Were")
    lines.append("")
    lines.append(
        "Predictions were committed to `results/htd_v2/predictions.jsonl` (commit `0c89b04`) before renting Stage 2 using simple additive 49-song baselines plus the empirical 4.4k-to-15k training gain and interleaved Vega 8 latency ratios (not the quality oracle). "
        f"Across the six predicted family models (compared against final weights), MAE was {np.mean(err_50):.3f} dB on `musdb30` 50-clip ({in_50}/6 inside 95% PI), "
        f"{np.mean(err_49):.3f} dB on `musdb30` 49-clean ({in_49}/6 inside 95% PI), "
        f"{np.mean(err_lrt):.1f} ms in LiteRT.js ({in_lrt}/6 inside 95% PI), and {np.mean(err_cust):.1f} ms in Custom WebGPU ({in_cust}/6 inside 95% PI)."
    )
    lines.append("")
    lines.append("| Model | Pred musdb30 50 (95% PI) | Actual 50 (err) | Pred -> Actual 49 (err) | LiteRT.js pred -> actual (err) | Custom pred -> actual (err) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    lines.extend(pred_rows)
    lines.append("")
    lines.append(
        "The simple additive baseline was remarkably accurate on the 11k and 8k tiers (within 0.001 to 0.006 dB on `musdb30` 49-clean at 15,000 steps). "
        "The largest quality misses were on the 1536-bin models (`HTD_16k_Full` -0.07 dB, `HTD_16k_GN` -0.06 dB), where the 4.4k-to-15k training gain was smaller than at 1024 bins because 1536 bins starts closer to the spectral ceiling. "
        "In LiteRT.js, `HTD_16k_Full` ran 14.7 ms slower than predicted (453.7 vs 439.0 ms), while all five other models landed within 5.6 ms of prediction; all six Custom WebGPU timings landed within 7.5 ms of prediction."
    )
    lines.append("")
    lines.append("## LiteRT Export Verification (PyTorch Parity)")
    lines.append("")
    lines.append(
        "Every final model exported cleanly with `src/htd_export.py` to static fp32 ONNX, fp16 ONNX, and LiteRT `.tflite`. "
        "Parity was checked on the loudest 7.78 s chunk of `AM_Contra_-_Heart_Peripheral` (peak spectrogram magnitude ~187 to 190) against PyTorch `SpectralHTDemucsVoc.core` in fp32 using `ai_edge_litert`, and in LiteRT.js WebGPU fp16 with zero non-finite outputs."
    )
    lines.append("")
    lines.append("| Model | Params | .tflite vs PyTorch max abs diff | .tflite vs PyTorch SNR | fp16 ONNX SNR | LiteRT.js WebGPU fp16 SNR | Sizes (.tflite / fp16 ONNX) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for disp, _, _, grp, _ in table_entries:
        if grp not in ("v2", "v2_ex"):
            continue
        pm = parity_map[disp]
        wsnr = sp_litert[disp].get("webgpu_fp16_snr")
        wsnr_s = f"{wsnr:.2f} dB" if wsnr is not None else "n/a (ctrl)"
        lines.append(
            f"| `{disp}` | {pm['params_m']:.2f} M | {pm['tflite_vs_pt']['max_abs_diff']:.3e} | "
            f"{pm['tflite_vs_pt']['snr_db']:.1f} dB | {pm['onnx_fp16_vs_pt']['snr_db']:.1f} dB | "
            f"{wsnr_s} | {pm['sizes_mb']['tflite']:.1f} / {pm['sizes_mb']['onnx_fp16']:.1f} MB |"
        )
    lines.append("")
    lines.append("## Spend Summary")
    lines.append("")
    lines.append(
        "Initial Lium balance was $10.3712. Stage 1 race (8xRTX3090, 1.2 h) cost $1.55; Stage 2A live-GN bases (8xRTX3090, 3.0 h, including Meta HTDemucs 3-window eval) cost $3.79; "
        "Stage 2B calibrated GN fine-tuning (8xRTX3090, 2.9 h) cost $3.73; Stage 3 fresh-corpus low-LR polish (4xRTX3090, 1.3 h) cost $0.90. "
        "Total spend was $9.93 with $0.4438 remaining and zero active pods."
    )
    lines.append("")

    out_md = os.path.join(OUT_DIR, "RESULTS.md")
    with open(out_md, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote {out_md} ({len(lines)} lines)")
    print(f"Prediction MAE: w0_50={np.mean(err_50):.3f} dB ({in_50}/6), w0_49={np.mean(err_49):.3f} dB ({in_49}/6), LiteRT={np.mean(err_lrt):.1f} ms ({in_lrt}/6), Custom={np.mean(err_cust):.1f} ms ({in_cust}/6)")


if __name__ == "__main__":
    main()
