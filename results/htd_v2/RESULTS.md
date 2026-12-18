# HTD v2 Family Results

The HTD v2 family keeps all four encoder and four decoder DConv blocks (which the published HTD models dropped at a cost of 0.37 to 0.39 dB) and folds GroupNorm only on the two high-resolution levels (L0 and L1, called `gn_highres`) after training live-GN bases to 15,000 steps. Every new model was evaluated in fp32 across all 50 clips of `data/sets/musdb30` plus the two prespecified extra 30 s windows (`win_a` and `win_b`, 150 clips total), matching `eval/evaluate.py` (verified to 0.0013 dB max abs difference on `HTD_16k_Full`). Speeds were measured on the local Ryzen 5 3501U / Radeon Vega 8 mini PC using 3-pass interleaved-control brackets (`ctrl -> cand -> ctrl`, control = `HTD_11k_Full` at 296.1 ms in LiteRT.js WebGPU fp16 and 143.5 ms in the Custom WebGPU engine `htd/bench/bench_gpu.mjs`). No layer in any model is 40 channels wide.

## Main Comparison Table

Quality is mean vocal uSDR in dB at zero overlap. The interval column is the song-clustered 95% confidence interval for the paired difference against Meta `HTDemucs` across all three prespecified windows on the 49 clean songs (excluding `PR_-_Happy_Daze`, combining song-cluster SE with the empirically measured same-seed paired SD of 0.0099 dB, df=4). Size lists deployment `.tflite` (fp32 flatbuffer) / `model_fp16.onnx` in MB. The four polished models (`HTD_16k_Full`, `HTD_16k_GN`, `HTD_16k_Fast_GN`, `HTD_11k_GN`) received 4,500 extra low-LR polish steps on a fresh 1,800-song corpus (`seed=2027`) after their 15,000-step Stage 2 training.

| Model | Group | Shape | musdb30 50-clip | musdb30 49-clean | 3-win 50-clip | 3-win 49-clean | 95% CI vs HTDemucs (3-win 49) | LiteRT.js WebGPU fp16 | Custom WebGPU fp16 | Size (tflite / fp16) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `HTDemucs` | Reference | dual-branch ref (167.5 GMAC) | 9.20 dB | 9.36 dB | 8.97 dB | 9.12 dB | ref (0.00 dB) | ~1792 ms* | n/a | ~84 MB (.th) |
| `HTD_16k_Full` | HTD v2 | 1536, live GN, tp2, FFN 4x | 9.12 dB | 9.24 dB | 8.98 dB | 9.10 dB | -0.01 [-0.22, +0.19] dB | 453.7 ms (17.1x) | 209.0 ms (37.2x) | 68.8 / 33.0 MB |
| `HTD_16k_GN` | HTD v2 | 1536, gn_highres, tp2, FFN 4x | 9.04 dB | 9.15 dB | 8.86 dB | 8.97 dB | -0.15 [-0.35, +0.06] dB | 317.3 ms (24.5x) | 198.2 ms (39.2x) | 68.7 / 33.0 MB |
| `HTD_16k_Fast_GN` | HTD v2 | 1536, gn_highres, tp4, FFN 2x | 9.00 dB | 9.11 dB | 8.79 dB | 8.90 dB | -0.22 [-0.43, -0.01] dB | 275.2 ms (28.3x) | 152.8 ms (50.9x) | 55.1 / 26.1 MB |
| `HTD_11k_Full` | HTD v2 | 1024, live GN, tp2, FFN 4x | 8.99 dB | 9.10 dB | 8.81 dB | 8.93 dB | -0.19 [-0.40, +0.02] dB | 296.1 ms (26.3x) | 143.5 ms (54.2x) | 67.0 / 32.7 MB |
| `HTD_11k_GN` | HTD v2 | 1024, gn_highres, tp2, FFN 4x | 8.89 dB | 9.00 dB | 8.73 dB | 8.83 dB | -0.28 [-0.50, -0.07] dB | 213.9 ms (36.4x) | 134.4 ms (57.9x) | 67.0 / 32.6 MB |
| `HTD_11k_Fast_GN` | HTD v2 | 1024, gn_highres, tp4, FFN 2x | 8.74 dB | 8.92 dB | 8.53 dB | 8.72 dB | -0.40 [-0.61, -0.18] dB | 188.1 ms (41.4x) | 112.4 ms (69.2x) | 53.7 / 26.0 MB |
| `HTD_11k_Fast_gn_all` | HTD v2 (gn_all) | 1024, gn_all, tp4, FFN 2x | 8.70 dB | 8.80 dB | 8.52 dB | 8.62 dB | -0.49 [-0.70, -0.28] dB | 167.3 ms (46.5x) | 110.0 ms (70.7x) | 53.6 / 25.9 MB |
| `HTD_8k_ASR_GN` | HTD v2 | 768, gn_highres, tp4, FFN 2x | 8.43 dB | 8.56 dB | 8.24 dB | 8.40 dB | -0.71 [-0.95, -0.48] dB | 146.8 ms (53.0x) | 90.4 ms (86.1x) | 53.0 / 25.9 MB |
| `HTD_8k_ASR_gn_all` | HTD v2 (gn_all) | 768, gn_all, tp4, FFN 2x | 8.35 dB | 8.45 dB | 8.21 dB | 8.31 dB | -0.80 [-1.03, -0.57] dB | 132.7 ms (58.6x) | 85.9 ms (90.5x) | 52.9 / 25.8 MB |
| `HTD_16k_HQ` | Published HTD | 1536, no dec DConv, tp2, FFN 4x | 8.81 dB | 8.93 dB | 8.67 dB | 8.79 dB | -0.33 [-0.53, -0.13] dB | 312.7 ms (24.9x) | 186.6 ms (41.7x) | 67.7 / 32.4 MB |
| `HTD_11k_HQ` | Published HTD | 1024, no dec DConv, tp2, FFN 4x | 8.66 dB | 8.77 dB | 8.49 dB | 8.61 dB | -0.51 [-0.73, -0.29] dB | 214.4 ms (36.3x) | 129.2 ms (60.2x) | 65.9 / 32.1 MB |
| `HTD_11k_Fast` | Published HTD | 1024, no dec DConv, tp4, FFN 2x | 8.48 dB | 8.59 dB | 8.32 dB | 8.43 dB | -0.68 [-0.89, -0.47] dB | 192.8 ms (40.4x) | 106.0 ms (73.4x) | 52.7 / 25.4 MB |
| `HTD_8k_Fast` | Published HTD | 768, no dec DConv, tp4, FFN 2x | 8.21 dB | 8.32 dB | 8.09 dB | 8.21 dB | -0.91 [-1.15, -0.67] dB | 147.4 ms (52.8x) | 82.9 ms (93.8x) | 52.0 / 25.3 MB |
| `HTD_8k_d1` | Published HTD | 768, enc d1, no dec DConv, tp4, FFN 2x | 7.96 dB | 8.07 dB | 7.84 dB | 7.94 dB | -1.17 [-1.42, -0.93] dB | 128.0 ms (60.8x) | 76.9 ms (101.2x) | 51.4 / 25.0 MB |

*Meta `HTDemucs` (`955717e8`, single model, 7.8 s chunks, no overlap) was scored in fp32 on the exact same 150 clips (`musdb30` 9.20 dB vs 9.22 dB previously published on the earlier clip build, `PR_-_Happy_Daze` +1.65 dB); its LiteRT.js chunk latency (~1792 ms, 4.34x RT) is carried from `results/models.json` because the original exported file is no longer on disk.

## What the Stage 1 Race Decided and Why

Stage 1 forked the saved 1024-bin (`r1_ctrl_s42`) and 1536-bin (`r2_band_1536`) ablation parents on one 8xRTX3090 pod (`seed=48`, 1,800 songs, `bs=6`, `lr=3e-4`), comparing live-GN continuation, full `gn_all` fold, high-resolution-only `gn_highres` fold (L0-1 folded, L2-3 live), and the `c3=256 / D384` width cut. Arms trailing their matched live-GN continuation by more than 0.25 dB on the 49 clean songs at step 1,100 were screened out; surviving arms ran to 4,400 steps and were evaluated seed-paired and song-clustered across all three windows (`results/htd_v2/race_analysis.json`).

1. High-resolution GN folding (`gn_highres`) beat full folding (`gn_all`) on both bands and was chosen for the v2 family. At 1536 bins (both arms ran to 4,400 steps), `gn_highres` lost 0.112 dB [0.047, 0.176] vs live GN on `3win_49`, whereas `gn_all` lost 0.220 dB [0.164, 0.276]: a direct seed-paired advantage of +0.108 dB [+0.050, +0.166] for `gn_highres`, cutting the fold quality penalty in half while keeping 81% of LiteRT.js's GN speedup (312.1 ms vs 281.8 ms, vs 439.0 ms live). At 1024 bins, `gn_highres` passed the step-1,100 screen (-0.112 dB vs live) while `gn_all` failed (-0.278 dB); at step 4,400, `race_1024_gn_highres` scored 8.719 dB (`3win_49`), beating Round 2's full 4,400-step `r2_gn_fixed` (8.631 dB from the same parent) by +0.088 dB for 16.1 ms in LiteRT.js. Stage 2B confirmed this at 15,000 steps: `gn_highres` beat `gn_all` by +0.117 dB (`musdb30` 49-clean) and +0.096 dB (`3win_49`) on `11k_Fast`, and by +0.109 dB (`musdb30` 49-clean) and +0.089 dB (`3win_49`) on `8k_ASR`.

2. The `c3=256 / D384` width cut was rejected on both bands. At step 1,100 it trailed live-GN continuation by 0.429 dB on 1024 bins (8.426 vs 8.855 dB) and by 0.454 dB on 1536 bins (8.540 vs 8.994 dB), failing screening decisively while offering less Custom WebGPU speedup (16%) than `tpool=4 + FFN 2x` (20%, which cost only 0.072 dB in the ablation).

3. Learning rate and bonus config adjustments from the race. Resuming converged live-GN parents at `lr=3e-4` dipped both continuations at step 1,100 (`race_1536_live_ctrl` dipped 0.18 dB and ended 0.014 dB below step 0), so Stage 2B fine-tuned calibrated `gn_highres` models at `lr=1.5e-4` instead of `3e-4`. A same-seed 15,000-step check on `HTD_16k_GN` confirmed `lr=1.5e-4` edged out `3e-4` on the 49 clean songs (9.140 vs 9.134 dB on `musdb30`, 8.936 vs 8.929 dB on `3win_49`). Because `tpool=4 + FFN 2x` was nearly free in the ablation and `gn_highres` worked so well at 1536 bins, we added `HTD_16k_Fast_GN` (1536 bins, `gn_highres`, `tpool=4`, FFN 2x) on a spare GPU; it became the strongest single Pareto jump over the published 16k model.

## Which New Models Beat Which Published Models on Both Speed and Quality

A new model is counted as beating a published model only when it is simultaneously faster in that engine and higher on all three quality metrics (`musdb30` 50-clip, `musdb30` 49-clean, and `3win_49`).

- `HTD_16k_Fast_GN` beats both engines: HTD_16k_HQ (+0.17 dB, -37.5 ms LiteRT, -33.8 ms Custom).
- `HTD_11k_Full` beats both engines: HTD_16k_HQ (+0.17 dB, -16.6 ms LiteRT, -43.1 ms Custom).
- `HTD_11k_GN` beats both engines: HTD_16k_HQ (+0.06 dB, -98.8 ms LiteRT, -52.2 ms Custom) | LiteRT.js only: HTD_11k_HQ (+0.22 dB, -0.5 ms LiteRT).
- `HTD_11k_Fast_GN` beats both engines: HTD_11k_HQ (+0.15 dB, -26.3 ms LiteRT, -16.8 ms Custom) | LiteRT.js only: HTD_11k_Fast (+0.33 dB, -4.7 ms LiteRT).
- `HTD_11k_Fast_gn_all` beats both engines: HTD_11k_HQ (+0.03 dB, -47.1 ms LiteRT, -19.2 ms Custom) | LiteRT.js only: HTD_11k_Fast (+0.21 dB, -25.5 ms LiteRT).
- `HTD_8k_ASR_GN` beats LiteRT.js only: HTD_8k_Fast (+0.24 dB, -0.6 ms LiteRT).
- `HTD_8k_ASR_gn_all` beats LiteRT.js only: HTD_8k_Fast (+0.13 dB, -14.7 ms LiteRT).

Two engine differences matter. In LiteRT.js WebGPU fp16, folding L0-1 GroupNorm recovers more latency than deleting all four decoder DConvs, so every v2 fast tier (`HTD_16k_Fast_GN`, `HTD_11k_GN`, `HTD_11k_Fast_GN`, `HTD_8k_ASR_GN`) beats its published counterpart on both speed and quality. In the Custom WebGPU engine (`htd/bench/bench_gpu.mjs`), live GroupNorm is already cheap, so the two lightest published models (`HTD_11k_Fast` at 106.0 ms, `HTD_8k_Fast` at 82.9 ms, `HTD_8k_d1` at 76.9 ms) remain 3 to 7 ms faster than the v2 models that keep decoder DConvs (`HTD_11k_Fast_GN` 112.4 ms, `HTD_8k_ASR_GN` 90.4 ms, `HTD_8k_ASR_gn_all` 85.9 ms), trading 5 to 9% Custom latency for 0.23 to 0.47 dB higher vocal SDR. Meanwhile `HTD_16k_Full` (453.7 ms LiteRT, 209.0 ms Custom) reaches 8.98 dB on 3-window 50-clip (`3win_49` 9.10 dB), matching or slightly edging out full dual-branch Meta `HTDemucs` (8.97 dB `3win_50`, 9.12 dB `3win_49`) at roughly 4x its LiteRT.js speed.

## How Wrong the Pre-Training Predictions Were

Predictions were committed to `results/htd_v2/predictions.jsonl` (commit `0c89b04`) before renting Stage 2 using simple additive 49-song baselines plus the empirical 4.4k-to-15k training gain and interleaved Vega 8 latency ratios (not the quality oracle). Across the six predicted family models (compared against final weights), MAE was 0.032 dB on `musdb30` 50-clip (6/6 inside 95% PI), 0.029 dB on `musdb30` 49-clean (6/6 inside 95% PI), 4.9 ms in LiteRT.js (6/6 inside 95% PI), and 3.5 ms in Custom WebGPU (5/6 inside 95% PI).

| Model | Pred musdb30 50 (95% PI) | Actual 50 (err) | Pred -> Actual 49 (err) | LiteRT.js pred -> actual (err) | Custom pred -> actual (err) |
|---|---:|---:|---:|---:|---:|
| `HTD_16k_Full` | 9.17 [8.93, 9.41] dB | 9.12 dB (-0.05) | 9.31 dB -> 9.24 dB (-0.07) | 439.0 -> 453.7 ms (+14.7) | 212.9 -> 209.0 ms (-3.9) |
| `HTD_16k_GN` | 9.07 [8.81, 9.33] dB | 9.04 dB (-0.03) | 9.21 dB -> 9.15 dB (-0.06) | 312.1 -> 317.3 ms (+5.2) | 199.5 -> 198.2 ms (-1.3) |
| `HTD_16k_Fast_GN` | 9.00 [8.73, 9.27] dB | 9.00 dB (-0.00) | 9.14 dB -> 9.11 dB (-0.03) | 274.4 -> 275.2 ms (+0.8) | 155.4 -> 152.8 ms (-2.6) |
| `HTD_11k_GN` | 8.85 [8.60, 9.10] dB | 8.89 dB (+0.04) | 8.99 dB -> 9.00 dB (+0.01) | 208.3 -> 213.9 ms (+5.6) | 141.9 -> 134.4 ms (-7.5) |
| `HTD_11k_Fast_GN` | 8.78 [8.52, 9.04] dB | 8.74 dB (-0.04) | 8.92 dB -> 8.92 dB (-0.00) | 188.0 -> 188.1 ms (+0.1) | 115.6 -> 112.4 ms (-3.2) |
| `HTD_8k_ASR_GN` | 8.41 [8.14, 8.68] dB | 8.43 dB (+0.02) | 8.55 dB -> 8.56 dB (+0.01) | 143.7 -> 146.8 ms (+3.1) | 93.0 -> 90.4 ms (-2.6) |

The simple additive baseline was remarkably accurate on the 11k and 8k tiers (within 0.001 to 0.006 dB on `musdb30` 49-clean at 15,000 steps). The largest quality misses were on the 1536-bin models (`HTD_16k_Full` -0.07 dB, `HTD_16k_GN` -0.06 dB), where the 4.4k-to-15k training gain was smaller than at 1024 bins because 1536 bins starts closer to the spectral ceiling. In LiteRT.js, `HTD_16k_Full` ran 14.7 ms slower than predicted (453.7 vs 439.0 ms), while all five other models landed within 5.6 ms of prediction; all six Custom WebGPU timings landed within 7.5 ms of prediction.

## LiteRT Export Verification (PyTorch Parity)

Every final model exported cleanly with `src/htd_export.py` to static fp32 ONNX, fp16 ONNX, and LiteRT `.tflite`. Parity was checked on the loudest 7.78 s chunk of `AM_Contra_-_Heart_Peripheral` (peak spectrogram magnitude ~187 to 190) against PyTorch `SpectralHTDemucsVoc.core` in fp32 using `ai_edge_litert`, and in LiteRT.js WebGPU fp16 with zero non-finite outputs.

| Model | Params | .tflite vs PyTorch max abs diff | .tflite vs PyTorch SNR | fp16 ONNX SNR | LiteRT.js WebGPU fp16 SNR | Sizes (.tflite / fp16 ONNX) |
|---|---:|---:|---:|---:|---:|---:|
| `HTD_16k_Full` | 15.86 M | 1.625e-03 | 110.9 dB | 64.5 dB | 46.95 dB | 68.8 / 33.0 MB |
| `HTD_16k_GN` | 15.86 M | 1.785e-03 | 108.9 dB | 63.3 dB | 46.68 dB | 68.7 / 33.0 MB |
| `HTD_16k_Fast_GN` | 12.71 M | 2.117e-03 | 108.4 dB | 63.9 dB | 46.65 dB | 55.1 / 26.1 MB |
| `HTD_11k_Full` | 15.85 M | 5.493e-04 | 115.3 dB | 62.0 dB | n/a (ctrl) | 67.0 / 32.7 MB |
| `HTD_11k_GN` | 15.85 M | 9.117e-04 | 113.8 dB | 62.9 dB | 46.53 dB | 67.0 / 32.6 MB |
| `HTD_11k_Fast_GN` | 12.71 M | 1.259e-03 | 112.5 dB | 63.7 dB | 45.09 dB | 53.7 / 26.0 MB |
| `HTD_11k_Fast_gn_all` | 12.71 M | 1.434e-03 | 112.8 dB | 65.3 dB | 47.07 dB | 53.6 / 25.9 MB |
| `HTD_8k_ASR_GN` | 12.70 M | 1.221e-03 | 113.8 dB | 63.4 dB | 46.45 dB | 53.0 / 25.9 MB |
| `HTD_8k_ASR_gn_all` | 12.70 M | 9.956e-04 | 114.9 dB | 63.7 dB | 46.31 dB | 52.9 / 25.8 MB |

## Spend Summary

Initial Lium balance was $10.3712. Stage 1 race (8xRTX3090, 1.2 h) cost $1.55; Stage 2A live-GN bases (8xRTX3090, 3.0 h, including Meta HTDemucs 3-window eval) cost $3.79; Stage 2B calibrated GN fine-tuning (8xRTX3090, 2.9 h) cost $3.73; Stage 3 fresh-corpus low-LR polish (4xRTX3090, 1.3 h) cost $0.90. Total spend was $9.93 with $0.4438 remaining and zero active pods.
