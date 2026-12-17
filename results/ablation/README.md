# HTDemucs Cut-Cost Ablation

Measured quality cost (`musdb30`, 50 clips, fp32 matching `eval/evaluate.py`) and Vega 8 / CPU latency savings of each cut to spectral-only HTDemucs (`htdemucs_ft` vocals `04573f0d`, distilled toward `Voc_FT_litert`).

**Control:** `11.0 kHz` (`dim_f=1024`), channels `48-96-192-384`, full 2-block live-GN DConv in all 4 encoder and 4 decoder levels, transformer layers `(0, 2, 4)`, `tpool=2`, FFN `4x` (`2048`). Every arm trained for the exact same **`4,400` steps** (`bs=6`, `lr=3e-4`, `warmup=440`, cosine decay to `0.05×lr` at step 4,400) on the same pre-downloaded 1,800-song corpus (`seed=2026`). Six control runs across 3 rounds (`2/round`) showed zero round/GPU drift (1-way ANOVA `F=0.75, p=0.54`): grand mean **`8.750 dB`**, seed SD **`0.068 dB`** (`df=5`; within-round spreads `0.086–0.117 dB`, pooled `df=3` SD `0.071 dB`). Control chunk latency (`7.78 s` audio): **LiteRT.js WebGPU fp16 `392.6 ms` (`19.8×` RT)**, **Custom WebGPU engine fp16 `161.1 ms` (`48.3×` RT)**, **ORT CPU 4 threads `968.7 ms` (`8.0×` RT)** — medians of shuffled multi-pass sessions on Ryzen 5 3501U / Radeon Vega 8 (`44–47 dB` LiteRT / `55–58 dB` Custom fp16 SNR, zero CPU fallbacks).

## Measured Costs and Speed Gains

Negative `dB lost` = quality **gain** (put-back); positive `ms saved` = **faster** than control. 95% CIs are paired over all 50 `musdb30` clips against same-round control, combining clip SE and seed noise (`df=5` control SD via Welch–Satterthwaite; strict Rule 5 calls a cut **FREE** only if CI rules out loss `> 0.10 dB`). Reproduced by `results/ablation/analyze.py --markdown`.

| Arm (change from control) | n | dB lost vs ctrl (95% CI) | Verdict | LiteRT.js WebGPU saved (abs) | Custom WebGPU saved (abs) | ORT CPU 4t saved (abs) |
|---|---:|---:|---|---:|---:|---:|
| `fullband_2048` (put back 22.0 kHz) | 1 | `-0.20` `[-0.42, +0.01]` | Couldn't tell* | `-363 ms` (`755 ms`) | `-160 ms` (`322 ms`) | `-1109 ms` (`2078 ms`) |
| `band_1536` (put back 16.5 kHz) | 1 | `-0.20` `[-0.41, +0.02]` | Couldn't tell* | `-198 ms` (`590 ms`) | `-74 ms` (`236 ms`) | `-546 ms` (`1515 ms`) |
| `tpool1` (put back `tpool=1`) | 2 | `-0.01` `[-0.16, +0.14]` | Couldn't tell | `-32 ms` (`425 ms`) | `-50 ms` (`212 ms`) | `-359 ms` (`1328 ms`) |
| `dec_no_bot2` (drop dec L2–L3 DConv) | 2 | `+0.06` `[-0.09, +0.21]` | Couldn't tell | `+16 ms` (`377 ms`) | `-2 ms` (`163 ms`) | `+41 ms` (`928 ms`) |
| `tpool4` (cut `tpool=4`) | 2 | `+0.12` `[-0.07, +0.30]` | Couldn't tell | `+72 ms` (`320 ms`) | `+13 ms` (`148 ms`) | `+86 ms` (`882 ms`) |
| `pair_tp4_decbot2` (`tpool=4` + dec L2–L3) | 1 | `+0.12` `[-0.10, +0.33]` | Couldn't tell | `+58 ms` (`335 ms`) | `+36 ms` (`126 ms`) | `+135 ms` (`834 ms`) |
| `gn_fixed` (folded GN, calibrated from trained ctrl†) | 1 | `+0.12` `[-0.11, +0.36]` | Couldn't tell | **`+162 ms` (`231 ms`)** | `+22 ms` (`139 ms`) | `+129 ms` (`840 ms`) |
| `ffn2x` (transformer FFN `4x → 2x`) | 2 | `+0.13` `[-0.11, +0.36]` | Couldn't tell | `+42 ms` (`351 ms`) | `+5 ms` (`156 ms`) | `-80 ms` (`1048 ms`)‡ |
| `pair_tp4_ffn2x` (`tpool=4` + FFN `2x`) | 1 | `+0.13` `[-0.10, +0.36]` | Couldn't tell | `+36 ms` (`357 ms`) | `+12 ms` (`149 ms`) | `+92 ms` (`876 ms`) |
| `pair_ffn2x_decbot2` (FFN `2x` + dec L2–L3) | 1 | `+0.17` `[-0.07, +0.41]` | Couldn't tell | `+57 ms` (`336 ms`) | `+25 ms` (`136 ms`) | `+75 ms` (`894 ms`) |
| `enc_d1` (encoder DConv `2 → 1` sub-block) | 1 | `+0.23` `[-0.03, +0.49]` | Couldn't tell | `+90 ms` (`302 ms`) | `+17 ms` (`144 ms`) | `+91 ms` (`878 ms`) |
| `dec_no_top2` (drop dec L0–L1 DConv) | 1 | **`+0.25` `[+0.03, +0.46]`** | **COSTS** | `+110 ms` (`282 ms`) | `+16 ms` (`145 ms`) | `+186 ms` (`783 ms`) |
| `dec_none` (drop all 4 dec DConvs) | 1 | **`+0.37` `[+0.15, +0.58]`** | **COSTS** | `+137 ms` (`255 ms`) | `+21 ms` (`140 ms`) | `+219 ms` (`750 ms`) |
| `band_768` (cut band to `8.3 kHz`) | 1 | **`+0.43` `[+0.20, +0.67]`** | **COSTS** | `+100 ms` (`293 ms`) | `+42 ms` (`119 ms`) | `+255 ms` (`714 ms`) |

\*Pooling both `>=1536`-bin put-backs (`n=2`) gives `-0.201 dB` (`95% CI [-0.35, -0.05]`); `band_1536` (`9.000 dB`) captures 100% of `fullband_2048`'s gain (`8.923 dB`) because the `Voc_FT` teacher rolls off at `17.6 kHz`. †`gn_fixed` was initialized from trained `r1_ctrl_s42` (`8.769 dB`, calibrated on 20 non-eval clips -> `7.70 dB` at step 0) and fine-tuned `4,400` steps (so it saw 8,800 total steps, giving ~`0.03–0.05 dB` extra-step tailwind vs fresh controls). ‡Host load jitter on shared mini PC (`load 3.5–6`).

## Key Findings

- **What's proven free:** **Nothing** meets Rule 5 (`95% CI` ruling out `>0.10 dB` loss) at `n=1–2` seeds given `0.068 dB` seed SD (`±0.15 dB` minimum 2-seed half-width). The closest to lossless is **`tpool=2` vs `tpool=1`**: putting `tpool=1` back gained `+0.01 dB` (`[-0.14, +0.16]`, `n=2`) while costing `32–50 ms` on WebGPU and `359 ms` on CPU. **`dec_no_bot2`** (`+0.06 dB`, `n=2`) is also small, but saves almost nothing (`+16 ms` LiteRT, `-2 ms` Custom).
- **What clearly isn't free:** Removing decoder DConvs is **not** free — **`dec_none`** costs **`+0.37 dB` `[+0.15, +0.58]`** (strict `df=3` CI `[+0.11, +0.63]`), and **`dec_no_top2`** costs **`+0.25 dB` `[+0.03, +0.46]`** (trailing control at every checkpoint 1.1k–4.4k). **`band_768`** costs **`+0.43 dB` `[+0.20, +0.67]`**.
- **What we couldn't tell (and the biggest surprise):** `enc_d1` (`+0.23 dB`), `ffn2x` (`+0.13 dB`), `tpool4` (`+0.12 dB`), `gn_fixed` (`+0.12 dB`), and the three pairs (`+0.12–0.17 dB`) all have 95% CIs that cross 0 (single/two-seed power), though every point estimate is a real ~`0.12–0.23 dB` drop. Crucially, **calibrated `gn_fixed` is the standout LiteRT.js optimization**: folding DConv GroupNorm saves **`+162 ms` (`+41%`, `33.7×` RT)** in LiteRT.js — **faster than `dec_none` (`255 ms`) at one-third the quality cost (`+0.12` vs `+0.37 dB`)** — and also beats `dec_none` in the custom WebGPU engine (`139` vs `140 ms`).
- **Gap to full HTDemucs (`9.22 dB`):** Our best put-back arm **`band_1536`** reached **`9.000 dB`** in `4,400` steps — a **`0.220 dB`** gap (`fullband_2048` `8.923 dB`, gap `0.297 dB`). This gap bundles the missing waveform half, the two dropped cross-attention layers, **and** training differences (4,400-step `Voc_FT` distillation on 1,800 songs vs Meta's supervised multi-stem training).
- **What the oracle got wrong:** Legacy `htd/quality_oracle.py` used an untrained `tpool=2` slice (`-11.05 dB` at step 0!) as teacher, so `tpool=1` looked like a `-0.98 dB` error. Refitting `htd/quality_oracle.py` using trained `r1_ctrl_s42` as teacher gave **`12/12` pre-training predictions inside 95% PI** (`MAE 0.074 dB`, `RMSE 0.106 dB`). It still missed **`band_768`** (`-0.23` vs `-0.43 dB` before multi-band fitting), **`gn_fixed`** (`-0.34` vs `-0.12 dB`; LS refit underestimates fine-tuning recovery), and **`dec_no_bot2`** (`-0.20` vs `-0.06 dB`). However, **cut pairs were sub-additive** (`pair_tp4_ffn2x` `-0.13` vs sum `-0.26`; `pair_tp4_decbot2` `-0.12` vs `-0.23`; `pair_ffn2x_decbot2` `-0.17` vs `-0.27`), so on the 3 Round 3 pairs the refitted oracle **beat the additive baseline (`MAE 0.035 dB` vs `0.113 dB`)**. Use measured single-cut averages for single cuts, and the refitted oracle's sub-additive scaling for combinations.

## Best 5 Models to Train for Real (and Cost Estimate)

Keep all 4 encoder and decoder DConvs; replace live DConv GroupNorm with calibrated `gn_fixed` for fast tiers instead of deleting decoder DConvs:

1. **`HTD_16k_Full`** (`dim_f=1536`, full live-GN DConv, `tpool=2`, FFN `4x`): ~`9.2–9.3 dB` full-trained, `236 ms` (`33×`) Custom / `590 ms` (`13×`) LiteRT.js.
2. **`HTD_16k_GN`** (same, calibrated `gn_fixed` from #1): ~`9.1 dB` (+0.3 dB over published `HTD_16k_HQ`), ~`205 ms` (`38×`) Custom / ~`345 ms` (`23×`) LiteRT.js.
3. **`HTD_11k_GN`** (`dim_f=1024`, calibrated `gn_fixed` from 11k base, `tpool=2`, FFN `4x`): ~`8.9–9.0 dB` (+0.3 dB over `HTD_11k_HQ`), `139 ms` (`56×`) Custom / `231 ms` (`34×`) LiteRT.js.
4. **`HTD_11k_Fast_GN`** (`dim_f=1024`, calibrated `gn_fixed`, `tpool=4`, FFN `2x`): ~`8.8 dB` (+0.3 dB over `HTD_11k_Fast`), ~`120 ms` (`65×`) Custom / ~`200 ms` (`39×`) LiteRT.js.
5. **`HTD_8k_ASR_GN`** (`dim_f=768`, calibrated `gn_fixed`, `tpool=4`, FFN `2x`, for 16 kHz ASR/lyrics): ~`8.4 dB` full-band, ~`95 ms` (`82×`) Custom / ~`155 ms` (`50×`) LiteRT.js.

**Cost estimate:** Stage A trains the 3–4 live-GN bases for `15,000` steps in parallel on one `8×RTX5080` (`$1.76/h`, ~`2.0 h` = **`$3.50`**) or `8×RTX3090` (`$1.28/h`, ~`2.6 h` = **`$3.35`**); Stage B calibrates & fine-tunes the 4 `gn_fixed` models for `6,000` steps (~`0.85 h` = **`$1.50`**). **Total: `~$4.85–$5.00`** (this entire 3-round / 24-arm ablation cost `$4.19` of `$4.56`, `$0.37` remaining).

---

## Revisited ($0 Local Follow-up after `NEXT.md` Review)

All 24 saved checkpoints were re-scored locally in fp32 on two prespecified extra 30 s windows per MUSDB18-HQ test track (`results/ablation/musdb30_extra_windows.tsv` -> `extra_windows_scores.jsonl`, 150 clips total), re-analyzed **seed-paired** (each arm against its exact same-seed control: R1->s42, R2->s44, R3->s46) and **song-clustered** (`results/ablation/analyze_v2.py` -> `analysis_v2.json`), and re-timed with **interleaved control brackets** (`speeds_interleaved.jsonl`). The official 50-clip headline above is preserved as-is; below is what changed.

### 1. `PR_-_Happy_Daze` Is Teacher Synth-Leakage, Not a Silent Metric Blowup
On `PR_-_Happy_Daze` (`VMR = -22.75 dB`, a 2 s chopped vocal loop under a dense synth mix), the **teacher `Voc_FT_litert` itself fails at `-8.86 dB`** (`est_rms=0.0380` vs `voc_rms=0.0142`, `corr_acc=+0.288`, `-13.4 dB` quiet-second leakage). HTDemucs-initialized students start clean (`~+3 dB`) and tip stochastically into imitating `Voc_FT`'s synth leakage (`r2_ctrl_s44` stays `+2.89 dB`, `leak_q=-41.4 dB`; `r3_ctrl_s47` tips to `-6.64 dB`; `r3_ffn2x_s46` hits `-8.23 dB`). By contrast, on #2 quietest `PR_-_Oh_No` (`-16.75 dB` VMR), `Voc_FT` is clean (`+3.45 dB`) and controls cluster tightly (`+4.34` to `+4.67 dB`, `leak_q=-44.7 dB`). Removing `PR_-_Happy_Daze` as a diagnostic collapses 6-control SD from `0.068` to **`0.014 dB`** (`3win_49`) and same-seed paired SD from `0.048` to **`0.010 dB`**.

### 2. What Changed Under Seed-Paired, Song-Clustered 3-Window Analysis
- **On all 50 songs (`3win_50_clustered`, 150 clips, same-seed paired SD `0.048 dB`):** 5 verdicts flipped from `Couldn't tell` to definitive calls: **`fullband_2048` `GAINS`** (`-0.15 [-0.30, -0.00]`), and **`dec_no_bot2`** (`+0.14 [+0.00, +0.28]`), **`pair_tp4_decbot2`** (`+0.19 [+0.05, +0.33]`), **`gn_fixed`** (`+0.19 [+0.06, +0.32]`), and **`enc_d1`** (`+0.26 [+0.12, +0.39]`) all flip to **`COSTS`** (on `official_w0_50` alone, `gn_fixed` and `enc_d1` flip to `COSTS`).
- **On the 49 clean songs (`3win_49_clustered`, 147 clips, same-seed paired SD `0.010 dB`):**
  - **`ffn2x` (`+0.015 [-0.009, +0.038]`) and `tpool4` (`+0.049 [+0.020, +0.079]`) flip to `FREE`** (<0.10 dB at 95% CI on `w0_49`, `new2win_49`, and `3win_49`)! 91% of `ffn2x`'s apparent 50-song loss came from `PR_-_Happy_Daze` alone.
  - **`band_1536` (`-0.177 [-0.245, -0.110]`) and `fullband_2048` (`-0.184 [-0.260, -0.108]`) both flip to `GAINS`** and are indistinguishable (`0.007 dB` apart) — park 2048 vs 1536. **`tpool1`** (`-0.025 [-0.051, -0.000]`) confirms `tpool=2` costs only `0.025 dB`.
  - **`gn_fixed`** costs **`+0.195 [+0.135, +0.256]`** (not `+0.12 dB`; `r2_gn_fixed` stayed clean on `PR_-_Happy_Daze`, masking `0.07 dB` of its true 49-song cost). `dec_no_bot2` (`+0.085`), `dec_no_top2` (`+0.256`), `enc_d1` (`+0.269`), `band_768` (`+0.356`), `dec_none` (`+0.387`) all **`COSTS`**.
  - **Additivity correction:** The earlier "sub-additivity" of Round 3 pairs was **100% a `PR_-_Happy_Daze` floor-saturation artifact** (hitting `-8 dB` once instead of twice). On the 49 clean songs (`3win_49`), all 3 pairs are **additive to slightly super-additive (+0.01–0.02 dB)**: `pair_tp4_ffn2x` `+0.072` vs sum `+0.064`; `pair_tp4_decbot2` `+0.152` vs `+0.134`; `pair_ffn2x_decbot2` `+0.117` vs `+0.099` (exact s46 sum `+0.103`).

### 3. Oracle Bug Fix & Blind Comparison (`oracle_blind_eval.json`)
Fixed `htd/ablation_oracle_r2.py` to score any non-1024 structural cut against its own same-K trained parent streaming 1 clip at a time (verified: `1536+gn_fixed -> 4.62 dB`, `1536+dec_none -> 13.66 dB`, `1536+c3=256 -> 9.22 dB`, `768+fast_gn -> 12.10 dB`, peak RSS `1.7 GB`). In blind round & 6-family holdouts, neither `logsnr` nor `gn_aware` beat `oracle_v1_powerlaw`, so both were discarded. Simple baselines beat the oracle whenever data exists: `last_observed_delta` wins repeats (`0.010` vs `0.046 dB` on `3win_49`); on clean 49-song pairs, `additive` (`0.0173`) and `oracle_v1` (`0.0171`) tie (while `worse_component` wins on noisy 50-song pairs, `0.018` vs `0.034`); and on held-out families, **`early_delta_1100` wins** (`MAE 0.085, Spearman 0.864` vs oracle `0.103, 0.667` on `3win_49`). Keep the oracle strictly as a `$0` triage filter.

### 4. Interleaved-Control Vega 8 Speeds (`speeds_interleaved.jsonl`, 3 passes)
Tight `ctrl -> cand -> ctrl` bracketing eliminated APU drift (Custom baseline `145.5 ms` `53.5×`, LiteRT.js baseline `296.9 ms` `26.2×`, ratio spread `±1–2%`) and exposed sharp engine divergence:

| Shape | Custom WebGPU norm (saved) | LiteRT.js WebGPU norm (saved) | Takeaway |
|---|---:|---:|---|
| `tpool4` / `ffn2x` | `122.7 ms (+15.6%)` / `135.6 (+6.8%)` | `276.1 ms (+7.0%)` / `287.9 (+3.0%)` | Both **FREE** on 49 songs; `tp4+ffn2x` = **`116.3 ms (+20.1%)`** Custom! |
| `dec_no_bot2` | `138.7 ms (+4.7%)` | `282.5 ms (+4.8%)` | Poor trade (`+0.085 dB` for `<5%` speed); drop it. |
| `gn_fixed` / `gn_highres` (L0–1) | `134.5 (+7.6%)` / `141.9 (+2.5%)` | **`192.2 (+35.3%)` / `208.3 (+29.9%)`** | `gn_highres` gets **85%** of LiteRT's GN gain while keeping live L2–3 GN! |
| `tp4_ffn2x_gn` (1024) | `110.4 ms (+24.1%, 70.4×)` | **`171.1 ms (+42.4%, 45.5×)`** | Best 11k fast combo across both engines. |
| `1536` live / `gn_highres` / `gn_all` | `212.9` / `199.5` / `195.8 ms` | `439.0` / **`312.1` / `281.8 ms`** | `1536_gn_all` beats live 1024 (`296.9 ms`) in LiteRT.js! |
| `1536_tp4_ffn2x_gn` / `768_tp4_ffn2x_gn` | `151.7 ms (51.3×)` / `87.5 ms (88.9×)` | `244.1 ms (31.9×)` / `131.6 ms (59.1×)` | Strong 16k fast & 8k ASR targets. |
| `c3_256_D384` (1024 / 1536) | **`121.9 (+16.2%)` / `177.6 (-16.6% vs 1536)`** | `289.0 (+2.7%)` / `414.6 (-5.6% vs 1536)` | Best width cut for **Custom** engine (negligible on LiteRT.js). |
| `1024_c0_32` / `1024_dec1x1_L01` | `135.5 (+6.9%)` / `133.1 (+8.5%)` | `262.2 (+11.7%)` / `288.6 (+2.8%)` | `c0_32` helps LiteRT; `dec1x1_L01` helps Custom only. |

### 5. Ready-to-Launch GPU Race Plan (`results/ablation/plan_race.json` — NOT Launched)
Fork saved `r1_ctrl_s42` (1024) and `r2_band_1536` (1536) parents on one 8-GPU pod (`seed=48`, matched `bs=6`, `SONGS=1800`, 4 arms/band): **live-GN continuation**, **full `gn_fixed`**, **high-res-only `gn_highres` (L0–1)**, and **`c3=256 / D384`** (best locally timed Custom-engine width cut). Screen all 8 at `1,100` steps (~13 min), finish credible arms (`<=0.25 dB` behind live continuation on 49 songs) to `4,400` steps (~25 min more), then score finalists locally on all 3 prespecified windows. **Estimated cost:** **`$1.17`** on `8×RTX3090` (`$1.28/h`, ~55 min) or **`$1.32`** on `8×RTX5080` (`$1.76/h`, ~45 min), followed by a preregistered `15k`-step 2-GPU confirmation (`~$0.70–$1.10`). Current Lium balance `$0.37` left untouched.
