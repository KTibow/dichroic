# HTD v2 Family Training — Running Log

Branch: `htd-v2` (branched from `dconv-ablation`)
Start: 2026-12-17 19:15 PST
Initial Lium balance: `$10.3712` (0 active pods; spend down to ~$0.30, never top up)

## Plan Overview
1. **Stage 1 (Race, `plan_race.json`, ~$1.20–$1.40 on 8×RTX3090 secure @ $1.28/h):**
   - Fork saved `r1_ctrl_s42` (1024) and `r2_band_1536` (1536) parents on one 8-GPU pod (`seed=48`, `bs=6`, `lr=3e-4`, `warmup=440`, `SONGS=1800` seed 2026).
   - 4 arms per band: live-GN continuation, full `gn_fixed`, high-res-only `gn_highres` (L0–1), and `c3=256/D384` (best Custom-engine width cut).
   - Screen at step 1,100 (keep children within `0.25 dB` of matched live-GN continuation on 49 clean songs), finish credible arms to step 4,400.
   - Analyze seed-paired, song-clustered over all 3 prespecified windows (`w0`, `wa`, `wb`), with and without `PR_-_Happy_Daze`. Record the GN-fold and width-cut decision before Stage 2.
2. **Stage 2 (The Family, 15,000 steps each):**
   - Commit pre-training predictions (`results/htd_v2/predictions.jsonl`) using simple baselines before renting.
   - Stage 2A: Train live-GN bases (15,000 steps) on `8×RTX3090` secure.
   - Stage 2B: Calibrate each GN fold from its *trained* live-GN base on 20 non-eval clips and fine-tune.
   - Any remaining budget above ~$0.30 goes to tuning the closest call, a second seed, or the race's best surprise (documented here before renting).
3. **Measure & Report:**
   - Score all new models, published HTD models, and HTDemucs on all 3 windows (50 clips + 2 extra windows, with and without `PR_-_Happy_Daze`).
   - Export all new models to LiteRT with PyTorch parity checks (max abs diff + SNR).
   - Run interleaved-control Vega 8 speed benchmarks on both LiteRT.js WebGPU fp16 and Custom WebGPU engine.
   - Produce `results/htd_v2/RESULTS.md`, `runs.jsonl`, `speeds.jsonl`, final weights, exports, and table builder script; verify `lium ps` empty.

---

## Log Entries

### 2026-12-17 19:15 — Initial Setup & Environment Check
- Checked branch `htd-v2`, available RAM `4.3 GiB`, disk `91 GB` free.
- Confirmed Lium balance `$10.3712`, 0 active pods, 0 schedules.
- Available `8×RTX3090` secure nodes in Japan at `$0.16/GPU·h` (`$1.28/h` total): `zesty-raven-44`, `cosmic-orbit-31`, `calm-lion-f4`, `gentle-shark-9d`.
- Prepared `data/sets/musdb30_win_a` (277 MB) and `data/sets/musdb30_win_b` (272 MB) from `results/ablation/musdb30_extra_windows.tsv`.
- Prepared all 8 Stage 1 race init checkpoints (`htd/htd_v2_prep_race.py`, peak RSS `2893 MB`):
  - 1024 step-0 2-clip check: `live_ctrl` `8.888 dB`, `gn_all` `7.755 dB` (`-1.134`), `gn_highres` `8.152 dB` (`-0.736`), `c3_256_D384` `7.704 dB` (LS refit beat direct `2.268`).
  - 1536 step-0 2-clip check: `live_ctrl` `8.842 dB`, `gn_all` `6.203 dB` (`-2.639`), `gn_highres` `8.030 dB` (`-0.812`, 1.83 dB less initial shock than `gn_all`), `c3_256_D384` `6.539 dB` (direct beat 1-clip LS `6.460`).
- Rented `zesty-raven-44` (`8×RTX3090`, secure, Japan, `$1.28/h`) as pod `lunar-orbit-5a` (`htd-v2-race`), server-side TTL `90m` (`2026-12-18 04:53 UTC`) & budget `$1.95` confirmed via `lium schedules list`. Pre-stage balance: `$10.3712`.
- Launched Stage 1 race (`run_v2_stage.py`): 8 arms, `seed=48`, `bs=6`, `lr=3e-4`, `warmup=440`, `SONGS=1800` (seed 2026), screen at `1,100` steps (`<=0.25 dB` behind matched live-GN continuation on 49 songs), finish to `4,400` steps, final fp32 eval on `musdb30` + `win_a` + `win_b`.

### 2026-12-17 20:36 — Stage 1 Race Complete, Pod Terminated, & Decision Recorded
- All 8 Stage 1 race arms completed and copied off safely in `65.9 min` on `lunar-orbit-5a` (`1.2h` @ `$1.28/h` ≈ `$1.55`).
- Terminated `lunar-orbit-5a` immediately; confirmed `lium ps` empty; post-Stage-1 balance: **`$8.8369`**.
- **Step-1,100 Screen Results (`musdb30_49`, threshold `<= 0.25 dB` behind matched live-GN continuation):**
  - 1024 band (`live_ctrl = 8.8549 dB`):
    - `race_1024_gn_highres`: **`8.7428 dB`** (`-0.1121 dB`) -> **PASSED**
    - `race_1024_gn_all`: `8.5769 dB` (`-0.2780 dB`) -> **SCREENED OUT**
    - `race_1024_c3_256_D384`: `8.4262 dB` (`-0.4287 dB`) -> **SCREENED OUT**
  - 1536 band (`live_ctrl = 8.9942 dB`):
    - `race_1536_gn_highres`: **`8.9110 dB`** (`-0.0832 dB`) -> **PASSED**
    - `race_1536_gn_all`: **`8.7788 dB`** (`-0.2154 dB`) -> **PASSED**
    - `race_1536_c3_256_D384`: `8.5402 dB` (`-0.4540 dB`) -> **SCREENED OUT**
- **Final 4,400-Step Seed-Paired, Song-Clustered 3-Window Analysis (`results/htd_v2/race_analysis.json`, using ablation `sd_pair_seed` with `df=4`):**
  - **1536 band (`3win_49_clustered`, 147 clips, `sd_pair_seed=0.0099`):**
    - `race_1536_live_ctrl`: `w0_50=9.0510`, `w0_49=9.1617`, `3win_50=8.8700`, `3win_49=8.9799` (`PR_-_Happy_Daze w0=+3.63`)
    - `race_1536_gn_highres`: `w0_50=8.9150`, `w0_49=9.0715`, `3win_50=8.6787`, `3win_49=8.8684` -> **loss vs live `+0.1115 dB` `[+0.047, +0.176]`** (`w0_49`: `+0.0902 [+0.021, +0.160]`)
    - `race_1536_gn_all`: `w0_50=8.8629`, `w0_49=8.9783`, `3win_50=8.6401`, `3win_49=8.7600` -> **loss vs live `+0.2200 dB` `[+0.164, +0.276]`** (`w0_49`: `+0.1834 [+0.101, +0.266]`)
    - **Direct seed-paired `gn_highres` vs `gn_all` (1536):** **`+0.1084 dB` `95% CI [+0.050, +0.166]`** on `3win_49_clustered` (`+0.0931 [+0.014, +0.172]` on `w0_49`). `gn_highres` cuts GN-fold quality loss in half while keeping 81% of LiteRT's GN speedup (`312.1` vs `281.8 ms`, still faster than published `HTD_16k_HQ` `318.5 ms`) and virtually identical Custom speed (`199.5` vs `195.8 ms`).
  - **1024 band (`3win_49_clustered`, 147 clips):**
    - `race_1024_live_ctrl`: `w0_50=8.8949`, `w0_49=9.0576`, `3win_50=8.7183`, `3win_49=8.8887` (`PR_-_Happy_Daze w0=+0.92`)
    - `race_1024_gn_highres`: `w0_50=8.7674`, `w0_49=8.8885`, `3win_50=8.5900`, `3win_49=8.7189` -> **loss vs live `+0.1698 dB` `[+0.115, +0.224]`** (`w0_49`: `+0.1691 [+0.102, +0.236]`, `w0_50`: `+0.1275 [-0.026, +0.281]`).
    - Cross-check vs Round 2's 4,400-step `r2_gn_fixed` (`gn_all`, same `r1_ctrl_s42` parent): `race_1024_gn_highres` (`3win_49=8.7189`, `w0_49=8.8885`) beats `r2_gn_fixed` (`3win_49=8.6314`, `w0_49=8.8040`) by **`+0.0875 dB`** (`w0_49: +0.0845 dB`), at only `16.1 ms` cost in LiteRT (`208.3` vs `192.2 ms`, still faster than published `HTD_11k_HQ` `214.2 ms`) and `7.4 ms` in Custom.
- **Stage 1 Decisions (Before Stage 2):**
  1. **Use `gn_highres` (L0–1 folded, L2–3 live) for ALL fast GN models (`HTD_16k_GN`, `HTD_11k_GN`, `HTD_11k_Fast_GN`, `HTD_8k_ASR_GN`, plus bonus `HTD_16k_Fast_GN`).** It cuts GN-fold loss roughly in half (`+0.09` to `+0.11 dB` better than `gn_all` on both bands) while keeping 81–85% of LiteRT's GN speedup. (We will still run one `8k_ASR_gn_all` on a spare Stage 2B GPU to check if the ultra-fast ASR tier benefits from the extra ~10 ms.)
  2. **Reject `c3=256 / D384` width cut on both bands.** It failed the 1,100-step screen by `>0.42 dB` on both 1024 and 1536 while delivering less Custom speedup (`16%`) than FREE `tpool=4 + FFN 2x` (`20%`).
  3. **Fine-tuning LR adjustment for Stage 2B:** Resuming trained parents at `lr=3e-4` shocked both live-GN continuations at step 1,100 (`race_1536_live_ctrl` dipped `-0.18 dB` and finished `-0.014 dB` below step 0). Stage 2A live-GN bases will train from `04573f0d` for a single smooth 15,000-step cycle (`lr=3e-4`, `warmup=800`, cosine to `0.03×lr`, plus a same-seed `lr=2e-4` test on GPU 7); Stage 2B calibrated `gn_highres` fine-tuning will use a gentler `lr=1.5e-4` (with one `3e-4` control on a spare GPU to confirm) over `12,000–15,000` steps.
  4. **Stage 2A 8-GPU Plan (~2.9h on 8×RTX3090 @ `$1.28/h` ≈ `$3.75`, leaving `~$5.10` for Stage 2B + optional Stage 3):**
     - GPU 0: `HTD_16k_Full` (1536, live-GN, tp2, FFN 4x, seed 42, `lr=3e-4`) — flagship #1 & base for `HTD_16k_GN`
     - GPU 1: `HTD_11k_Full` (1024, live-GN, tp2, FFN 4x, seed 42, `lr=3e-4`) — base for `HTD_11k_GN`
     - GPU 2: `HTD_11k_Fast_Base` (1024, live-GN, tp4, FFN 2x, seed 42, `lr=3e-4`) — base for `HTD_11k_Fast_GN`
     - GPU 3: `HTD_8k_ASR_Base` (768, live-GN, tp4, FFN 2x, seed 42, `lr=3e-4`) — base for `HTD_8k_ASR_GN`
     - GPU 4: `HTD_16k_Fast_Base` (1536, live-GN, tp4, FFN 2x, seed 42, `lr=3e-4`) — base for bonus `HTD_16k_Fast_GN` (`tp4+ffn2x` is FREE on 49 songs and +20% faster on Custom WebGPU)
     - GPU 5: `HTD_16k_Full_s43` (1536, live-GN, tp2, FFN 4x, seed 43, `lr=3e-4`) — 2nd 15k seed for flagship `HTD_16k_Full`
     - GPU 6: `HTD_11k_Full_s43` (1024, live-GN, tp2, FFN 4x, seed 43, `lr=3e-4`) — 2nd 15k seed for `HTD_11k_Full`
     - GPU 7: `HTD_16k_Full_lr2e4` (1536, live-GN, tp2, FFN 4x, seed 42, `lr=2e-4`) — same-seed LR comparison at 15k steps
     - Bonus (0 extra pod time): score Meta `htdemucs` (`955717e8`) on GPU 3 after `HTD_8k_ASR_Base` finishes, across all 3 windows (`musdb30`, `win_a`, `win_b`).

### 2026-12-17 20:40 — Stage 2A Pod Rented & Launched
- Pre-stage balance: `$8.8369`. Pre-training predictions committed to `results/htd_v2/predictions.jsonl` (`0c89b04`) before renting.
- Rented `zesty-raven-44` (`8×RTX3090`, secure, Japan, `$1.28/h`) as pod `cosmic-fox-d5` (`htd-v2-s2a`), server-side TTL `210m` (`2026-12-18 08:09 UTC`) & budget `$4.50` confirmed via `lium schedules list`.
- Launched 8 live-GN base runs (`15,000` steps, `bs=6`, `warmup=800`, `eval_every=3000`, `SONGS=1800` seed 2026, final 3-window fp32 eval) with incremental per-arm weight pulling.

### 2026-12-17 23:37 — Stage 2A Complete, Meta HTDemucs Scored, & Pod Terminated
- All 8 Stage 2A 15,000-step live-GN bases finished and copied off safely in `170.2 min` on `cosmic-fox-d5`.
- Scored Meta's official dual-branch `htdemucs` (`955717e8`, `segment=7.8s`, no overlap matching `eval/evaluate.py`) on GPU 0 across all 3 prespecified windows (`results/htd_v2/htdemucs_eval.json`):
  - `HTDemucs`: `w0_50 = 9.2047 dB`, `w0_49 = 9.3588 dB` (`PR_-_Happy_Daze = +1.65`), `3win_50 = 8.9691 dB`, `3win_49 = 9.1156 dB`.
- Terminated `cosmic-fox-d5` immediately (`3.0h` @ `$1.28/h` ≈ `$3.79`). Confirmed `lium ps` empty; post-Stage-2A balance: **`$5.0625`**.
- **Stage 2A 15,000-Step Live-GN Results (fp32, all 3 windows):**
  - `HTD_16k_Full` (s42, `3e-4`): `w0_50 = 9.1089`, `w0_49 = 9.2378`, `3win_50 = 8.9338`, `3win_49 = 9.0646` (Happy Daze clean: `+2.79 / +1.47 / +3.31`). Within `0.035 dB` (`3win_50`) / `0.051 dB` (`3win_49`) of dual-branch Meta `HTDemucs`!
  - `HTD_16k_Full_s43` (s43, `3e-4`): `w0_50 = 8.9838`, `w0_49 = 9.2666`, `3win_50 = 8.7853`, `3win_49 = 9.0772` (Happy Daze tipped: `-4.87 / -7.58 / -4.09`).
  - `HTD_16k_Full_lr2e4` (s42, `2e-4`): `w0_50 = 8.9778`, `w0_49 = 9.2499`, `3win_50 = 8.7880`, `3win_49 = 9.0729` (Happy Daze tipped: `-4.35 / -7.41 / -3.75`). On 49 clean songs, all three 16k_Full runs agree within `0.013 dB` (`3win_49` SD `0.006 dB`).
  - `HTD_16k_Fast_Base` (s42, tp4, FFN 2x): `w0_50 = 9.0459`, `w0_49 = 9.1623`, `3win_50 = 8.8244`, `3win_49 = 8.9761` (`-0.088 dB` vs `HTD_16k_Full` on `3win_49`, closely matching additive `-0.072 dB`!).
  - `HTD_11k_Full_s43` (s43, `3e-4`): `w0_50 = 8.9858`, `w0_49 = 9.1033`, `3win_50 = 8.8084`, `3win_49 = 8.9287` (Happy Daze clean: `+3.23 / +1.78 / +3.73`). Selected as parent for `HTD_11k_GN` over s42 (`w0_49=9.0639, 3win_49=8.9178, hd=-0.23`).
  - `HTD_11k_Fast_Base` (s42, tp4, FFN 2x): `w0_50 = 8.8204`, `w0_49 = 8.9832`, `3win_50 = 8.6557`, `3win_49 = 8.8349`.
  - `HTD_8k_ASR_Base` (s42, tp4, FFN 2x): `w0_50 = 8.4440`, `w0_49 = 8.6398`, `3win_50 = 8.2845`, `3win_49 = 8.5118`.
- **Stage 2B Plan (Calibrated GN Fine-Tuning, 15,000 steps each on 8×RTX3090 @ `$1.28/h`, est. ~2.9h ≈ `$3.75`, leaving `~$1.30`):**
  - Every GN model is calibrated on 20 held-out clips (`clip_08..27.npy`) from its *trained 15k live-GN base* before fine-tuning.
  - GPU 0: `HTD_16k_GN` (`1536`, `gn_highres`, tp2, FFN 4x, `lr=1.5e-4`, parent `HTD_16k_Full`)
  - GPU 1: `HTD_11k_GN` (`1024`, `gn_highres`, tp2, FFN 4x, `lr=1.5e-4`, parent `HTD_11k_Full_s43`)
  - GPU 2: `HTD_11k_Fast_GN` (`1024`, `gn_highres`, tp4, FFN 2x, `lr=1.5e-4`, parent `HTD_11k_Fast_Base`)
  - GPU 3: `HTD_8k_ASR_GN` (`768`, `gn_highres`, tp4, FFN 2x, `lr=1.5e-4`, parent `HTD_8k_ASR_Base`)
  - GPU 4: `HTD_16k_Fast_GN` (`1536`, `gn_highres`, tp4, FFN 2x, `lr=1.5e-4`, parent `HTD_16k_Fast_Base`)
  - GPU 5: `HTD_16k_GN_lr3e4` (`1536`, `gn_highres`, tp2, FFN 4x, `lr=3e-4`, parent `HTD_16k_Full` — head-to-head LR check vs GPU 0)
  - GPU 6: `HTD_8k_ASR_gn_all` (`768`, `gn_all`, tp4, FFN 2x, `lr=1.5e-4`, parent `HTD_8k_ASR_Base` — checks ultra-fast ASR tier)
  - GPU 7: `HTD_11k_Fast_gn_all` (`1024`, `gn_all`, tp4, FFN 2x, `lr=1.5e-4`, parent `HTD_11k_Fast_Base` — checks ultra-fast 11k tier)

### 2026-12-17 23:45 — Stage 2B Pod Rented & Launched
- Pre-stage balance: `$5.0625`. All 7 calibrated GN-folded inits built (`htd/htd_v2_prep_s2b.py`, peak RSS `2826 MB`):
  - `gn_highres` step-0 2-clip shocks: `16k_GN` `-0.689 dB`, `11k_GN` `-0.636 dB`, `11k_Fast_GN` `-0.837 dB`, `8k_ASR_GN` `-0.746 dB`, `16k_Fast_GN` `-0.843 dB`.
  - `gn_all` step-0 2-clip shocks: `8k_ASR_gn_all` `-1.490 dB`, `11k_Fast_gn_all` `-1.625 dB` (roughly 2× larger initial shock than `gn_highres`).
- Rented `zesty-raven-44` (`8×RTX3090`, secure, Japan, `$1.28/h`) as pod `noble-orbit-88` (`htd-v2-s2b`), server-side TTL `210m` (`2026-12-18 11:12 UTC`) & spend cap `$4.45` confirmed via `lium schedules list`.
- Launched all 8 calibrated GN models (`15,000` steps, `bs=6`, `warmup=600`, `lr_min_ratio=0.02`, `eval_every=3000`, `SONGS=1800` seed 2026) with incremental per-arm weight pulling.

### 2026-12-18 02:40 — Stage 2B Complete, Pod Terminated, & Stage 3 Plan
- All 8 Stage 2B 15,000-step calibrated GN models finished and copied off safely in `168.9 min` on `noble-orbit-88`.
- Terminated `noble-orbit-88` immediately (`2.9h` @ `$1.28/h` ≈ `$3.73`). Confirmed `lium ps` empty; post-Stage-2B balance: **`$1.3429`**.
- **Stage 2B 15,000-Step Calibrated GN Results (fp32, all 3 windows):**
  - `HTD_16k_GN` (`gn_highres`, `lr=1.5e-4`): `w0_50 = 8.9847`, `w0_49 = 9.1403`, `3win_50 = 8.7978`, `3win_49 = 8.9363` (Happy Daze `+1.36/+1.38/+3.31`). Beats `HTD_16k_GN_lr3e4` on 49 songs (`9.1403` vs `9.1343`, `3win_49: 8.9363` vs `8.9290`), though `lr=3e-4` stayed cleaner on Happy Daze (`+3.52/+2.77/+3.60` -> `w0_50 = 9.0219`, `3win_50 = 8.8164`).
  - `HTD_16k_Fast_GN` (`gn_highres`, tp4, FFN 2x, `lr=1.5e-4`): `w0_50 = 8.9754`, `w0_49 = 9.0843`, `3win_50 = 8.7307`, `3win_49 = 8.8478` (Happy Daze `+3.64/+1.58/+3.75`). Beats published `HTD_16k_HQ` (`8.814/8.931`) by `+0.16 dB` while running faster on BOTH engines!
  - `HTD_11k_GN` (`gn_highres`, tp2, FFN 4x, `lr=1.5e-4`): `w0_50 = 8.8186`, `w0_49 = 8.9886`, `3win_50 = 8.6343`, `3win_49 = 8.8030` (predicted `w0_49 = 8.99` -> `0.001 dB` error!). Beats published `HTD_11k_HQ` (`8.656/8.773`) by `+0.22 dB` (49-clip) AND beats published `HTD_16k_HQ` (`8.814/8.931`)!
  - `HTD_11k_Fast_GN` (`gn_highres`, tp4, FFN 2x, `lr=1.5e-4`): `w0_50 = 8.7374`, `w0_49 = 8.9193`, `3win_50 = 8.5309`, `3win_49 = 8.7202` (predicted `w0_49 = 8.92` -> `0.001 dB` error!). Beats `HTD_11k_Fast_gn_all` (`w0_49 = 8.8021`, `3win_49 = 8.6241`) by **`+0.117 dB` (`w0_49`) / `+0.096 dB` (`3win_49`)**, confirming Stage 1's `gn_highres` choice at 15k!
  - `HTD_8k_ASR_GN` (`gn_highres`, tp4, FFN 2x, `lr=1.5e-4`): `w0_50 = 8.4343`, `w0_49 = 8.5562`, `3win_50 = 8.2433`, `3win_49 = 8.4031` (predicted `8.55 / 8.40` -> `0.006 dB` error!). Beats `HTD_8k_ASR_gn_all` (`w0_49 = 8.4468`, `3win_49 = 8.3144`) by **`+0.109 dB` (`w0_49`) / `+0.089 dB` (`3win_49`)**!
- **Stage 3 Plan (Remaining Budget `$1.3429`, target spend `~$0.85–$0.92` to finish safely around `~$0.42–$0.49`):**
  - Why: All Stage 2A/2B runs converged smoothly on the same 1,800-song `seed=2026` corpus (`+0.006–0.022 dB` in the last 3k steps). Using `$0.80/h` on `4×RTX3090` (`eager-orbit-68`, US secure, `--ttl 75m --budget 1.00`), we run `+4,500` low-LR cosine-tail polish steps (`lr=6e-5 -> 3e-6`, `warmup=200`, `seed=49`) on a **fresh 1,800-song corpus (`CORPUS_SEED=2027`)** for the 4 closest-call / highest-impact models:
    - GPU 0: `HTD_16k_Full_p20k` (from `HTD_16k_Full`, `3win_50=8.934` vs Meta `HTDemucs` `8.969` — only `0.035 dB` away from matching dual-branch HTDemucs!)
    - GPU 1: `HTD_16k_GN_p20k` (from `HTD_16k_GN`, flagship deployable LiteRT model, testing fresh-data closing of the remaining `0.10 dB` gap to `HTD_16k_Full`)
    - GPU 2: `HTD_11k_GN_p20k` (from `HTD_11k_GN`, sitting at `8.989` 49-clip / `8.819` 50-clip right on the boundary of `9.00` and beating `HTD_16k_HQ`)
    - GPU 3: `HTD_16k_Fast_GN_p20k` (from `HTD_16k_Fast_GN`, the race's best surprise — `8.975 / 9.084`, faster than `HTD_16k_HQ` on both engines, within `0.025 dB` of `9.00 dB` on 50-clip `musdb30`!)

### 2026-12-18 02:42 — Stage 3 Pod Rented & Launched
- Pre-stage balance: `$1.3429`.
- Rented `gentle-wolf-77` (`4×RTX3090`, Europe, `$0.72/h`) as pod `golden-hawk-ea` (`htd-v2-s3`), server-side TTL `75m` (`2026-12-18 11:56 UTC`) & spend cap `$0.90` confirmed via `lium schedules list` (guarantees >= `$0.44` remaining balance).
- Launched 4 fresh-corpus (`SONGS=1800, seed=2027`) low-LR polish runs (`4,500` steps, `eval_every=1500`, `warmup=200`). In parallel, exporting finalized Stage 2B models to LiteRT with PyTorch parity checks.

### 2026-12-18 03:58 — Stage 3 Complete, Pod Terminated, All GPU Work Done
- All 4 Stage 3 fresh-corpus low-LR polish runs finished (`4,500` steps) and copied off safely in `69.2 min` on `golden-hawk-ea` (`1.3h` @ `$0.72/h` ≈ `$0.90`).
- Terminated `golden-hawk-ea` immediately; confirmed `lium ps` and `lium schedules list` empty. Final Lium balance: **`$0.4438`** (total spend across all 4 stages: `$9.93` of `$10.37`).
- **Every single Stage 3 model improved on BOTH 50-clip and 49-clip across all 3 windows, AND stayed 100% clean on `PR_-_Happy_Daze` (`+2.91` to `+3.75 dB`):**
  - `HTD_16k_Full_p20k`: `w0_50 = 9.1206` (`+0.012`), `w0_49 = 9.2394` (`+0.002`), **`3win_50 = 8.9846`** (`+0.051`, beats Meta `HTDemucs` `8.9691` by `+0.016 dB`!), **`3win_49 = 9.1015`** (`+0.037`, within `0.014 dB` of Meta `HTDemucs` `9.1156`!).
  - `HTD_16k_GN_p20k`: **`w0_50 = 9.0371`** (`+0.052`), `w0_49 = 9.1525` (`+0.012`), `3win_50 = 8.8559` (`+0.058`), `3win_49 = 8.9702` (`+0.034`).
  - `HTD_16k_Fast_GN_p20k`: **`w0_50 = 8.9971`** (`+0.022`), `w0_49 = 9.1058` (`+0.022`), `3win_50 = 8.7891` (`+0.058`), `3win_49 = 8.8954` (`+0.048`).
  - `HTD_11k_GN_p20k`: **`w0_50 = 8.8897`** (`+0.071`), `w0_49 = 8.9960` (`+0.007`), `3win_50 = 8.7265` (`+0.092`), `3win_49 = 8.8329` (`+0.030`). Beats published `HTD_16k_HQ` (`8.814 / 8.931 / 8.673 / 8.787`) on all four metrics!
- Exporting the 4 polished final checkpoints to LiteRT with exact PyTorch parity checks, then running 3-pass interleaved-control Vega 8 speed benchmarks (LiteRT.js WebGPU fp16 + Custom WebGPU engine) across all new v2 models and all 5 published HTD models together.

### 2026-12-18 04:15 — LiteRT Exports, Interleaved Vega 8 Speeds, & Final Report Complete
- All 9 final v2 EMA weights copied to `results/htd_v2/weights/` and exported to static fp32 ONNX, fp16 ONNX, and LiteRT `.tflite` in `results/htd_v2/exports/` (`exports_parity.jsonl`):
  - Every `.tflite` export matches PyTorch within `max_abs_diff = 5.49e-4` to `2.12e-3` (`108.4–115.3 dB` SNR on peak ~190 real audio chunk), fp16 ONNX `62.0–65.3 dB` SNR, LiteRT.js WebGPU fp16 `45.1–47.1 dB` SNR with 0 non-finite outputs.
- Consolidated all 34 runs (8 Stage 1 race + 8 Stage 2A + 8 Stage 2B + 4 Stage 3 + 5 published HTD + 1 Meta HTDemucs) into `results/htd_v2/runs.jsonl`.
- Completed 3-pass interleaved-control Vega 8 speed benchmarks (`results/htd_v2/speeds.jsonl`, 28 records across 14 models × 2 WebGPU engines; control `HTD_11k_Full` = `296.1 ms` LiteRT.js / `143.5 ms` Custom WebGPU).
- Generated `results/htd_v2/RESULTS.md` via `results/htd_v2/build_results.py`.
- Prediction accuracy across the 6 predicted family models: `musdb30` 50-clip MAE `0.032 dB` (`6/6` in 95% PI), 49-clean MAE `0.029 dB` (`6/6`), LiteRT.js MAE `4.9 ms` (`6/6`), Custom WebGPU MAE `3.5 ms` (`5/6`).
- Final check: `lium ps` empty, `lium schedules list` empty, final balance `$0.4438`, branch `htd-v2` clean and committed locally (not pushed; `README.md` and `htd/README.md` untouched).
