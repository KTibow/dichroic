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
