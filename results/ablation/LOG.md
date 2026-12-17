# HTDemucs Cut-Cost Ablation — Running Log

Branch: `dconv-ablation`
Start: 2026-12-14 20:05 PST
Initial Lium balance: `$4.5606` (no active pods)

## Plan & Checklist
1. Verify local tooling (`arch.py`, `htd/engine`, `src/htd_export.py`, `eval/evaluate.py`, `htd/quality_oracle.py`) across all Round 1 & Round 2 architectures (including `dim_f=2048`, `tpool=1`, decoder DConvs, `gn_fixed`).
2. Build deterministic training & evaluation harness (`htd/ablation_train.py`) matching `eval/evaluate.py` across all 50 `data/sets/musdb30` clips at every checkpoint, saving per-clip scores, logs, and final weights.
3. Measure pre-training quality oracle predictions (`results/ablation/predictions.jsonl`) and verify local speed benchmark pipeline on Vega 8 (LiteRT.js WebGPU, custom engine WebGPU, ORT CPU 4-thread).
4. **Round 1** (8×RTX3090 secure node, ~1 hr, ~$1.40):
   - `r1_ctrl_s42` (Control, seed 42)
   - `r1_ctrl_s43` (Control, seed 43)
   - `r1_fullband_2048` (Put back `dim_f=2048`)
   - `r1_tpool1` (Put back `tpool=1`)
   - `r1_dec_none` (Cut all 4 decoder DConvs)
   - `r1_dec_no_top2` (Cut top 2 decoder DConvs: L0-1)
   - `r1_enc_d1` (Cut encoder DConv to 1 sub-block)
   - `r1_tpool4` (Cut `tpool=4`)
5. Analyze Round 1, refit `quality_oracle.py`, commit Round 2 predictions BEFORE renting, design & run **Round 2** (~1 hr, ~$1.40).
6. Analyze Round 2, refit oracle, commit Round 3 predictions BEFORE renting, design & run **Round 3** (~1 hr, ~$1.30, leaving buffer so copying finishes before balance hits $0).
7. Run complete paired shuffled speed benchmarks (LiteRT.js WebGPU, custom WebGPU engine, ORT CPU 4-thread) for every arm with control in the same session.
8. Write `results/ablation/analyze.py` and one-page `results/ablation/README.md`, verify `lium ps` is empty.

---

## Log Entries

### 2026-12-14 20:10 — Setup & Code Audit
- Created branch `dconv-ablation` from `htdemucs-family`.
- Confirmed Lium balance `$4.5606`, `0` active pods. `cosmic-orbit-31` (8×RTX3090 secure, JP, 390W, `$0.16/GPU·h` = `$1.28/h`) available.
- Confirmed `data/sets/musdb30` has 50 clips (268 MB).
- Confirmed `.venv-htd` has PyTorch 2.15+cpu, onnx, onnxruntime, soundfile, scipy, onnx2tf, onnxsim, onnxconverter_common.
- Confirmed `dconv_dec` indexing: `("none", "none", "full", "full")` removes top two (L0, L1) decoder DConvs; `("full", "full", "none", "none")` removes bottom two (L2, L3).
- Noted `src/htd_export.py` currently only supports `HTDStudent` (no decoder DConv, no `gn_fixed`). Will extend it cleanly to support arbitrary `SpectralHTDemucsVoc` graphs for LiteRT.js benchmarking.

### 2026-12-14 20:21 — Round 1 Pod Rented & Deployed
- Pre-round Lium balance: `$4.5606`.
- Rented `cosmic-orbit-31` (`8×RTX3090`, secure, JP, `$1.28/h`) as pod `golden-hawk-f5` (`htd-abl-r1`).
- Server-side removal deadline set to `90m` (`2026-12-15 05:50 UTC`), confirmed via `lium schedules list`.
- Bundle staged (`464 MB`): `ablation_train.py`, `04573f0d-f3cf25b2.th`, `vocft_t512.onnx`, all 50 `data/sets/musdb30` clips, 20 `val_clips`.
- Pre-training `quality_oracle.py` predictions committed to `results/ablation/predictions.jsonl`.
- Launching Round 1 with `SONGS=1800` (full corpus download before training), throughput-calibrated `max_steps` targeting ~50 min training, and automatic per-arm pull upon completion.

### 2026-12-14 20:43 — Round 1 Corpus Complete & 8-GPU Training Running
- Full 1,800-song corpus downloaded before any arm started (~15 min).
- Throughput test (`bs=6`): `r1_fullband_2048` 97.0 steps/min (12.47 GB VRAM), `r1_tpool1` 107.9 steps/min (7.04 GB), `r1_ctrl_s42` 107.9 steps/min (6.75 GB).
- Selected schedule for all 8 arms: `bs=6`, `max_steps=4400`, `eval_every=1100` (50-clip musdb30 at 0/1100/2200/3300/4400), `warmup=440`, `lr=3e-4`, cosine decay to `0.05*lr` at step 4400. Est. slowest arm ~47.9 min (finishes ~21:31 PST, well inside 21:50 PST TTL).
- Step-0 50-clip musdb30 baselines recorded for all 8 arms; training underway on all 8 RTX 3090s.

### 2026-12-14 21:31 — Round 1 Complete & Pod Terminated
- All 8 arms completed `4,400` steps cleanly (`bs=6`, `warmup=440`, `eval_every=1100`, `SONGS=1800`, 50-clip `musdb30` at every checkpoint) and were pulled automatically (`final_ema.pt`, `core.onnx`, `eval_history.jsonl`, `summary.json`, logs).
- Terminated `golden-hawk-f5` immediately (`1.2h` @ `$1.28/h` ≈ `$1.51`). Confirmed `lium ps` empty; balance `$3.0630`.
- Round 1 `musdb30` (50 clips, fp32) results:
  - `r1_ctrl_s42`: `8.7686 dB`, `r1_ctrl_s43`: `8.6712 dB` -> Control mean `8.7199 dB`, spread `0.0974 dB`, `sd_seed = 0.0689 dB` (`df=1`).
  - `r1_fullband_2048`: `8.9227 dB` (`+0.203 dB` vs ctrl mean; gap to HTDemucs `9.22 dB` is `+0.297 dB`, which also includes waveform half, cross-attention, and training differences).
  - `r1_tpool1`: `8.7290 dB` (`+0.009 dB` vs ctrl mean — putting back `tpool=1` buys essentially nothing over `tpool=2`).
  - `r1_tpool4`: `8.6238 dB` (`-0.096 dB` vs ctrl mean — borderline, needs 2nd seed).
  - `r1_enc_d1`: `8.4898 dB` (`-0.230 dB` vs ctrl mean — real cost).
  - `r1_dec_no_top2`: `8.4738 dB` (`-0.246 dB` vs ctrl mean — NOT free; behind at every checkpoint).
  - `r1_dec_none`: `8.3534 dB` (`-0.366 dB` vs ctrl mean — NOT free; debunks prior session's "literally FREE" claim).

### 2026-12-16 17:05 — Resuming After Local OOM Crash
- On Dec 14 at 21:34 PST, `htd/ablation_prep_r2.py` peaked at ~6 GB RAM while simultaneously holding 2048-bin tensors and a 4-clip teacher activation pyramid, triggering the OOM killer.
- All Round 1 files, `plan_r2.json`, `inits_r2/r2_ffn2x.pt` (12.70M), and `inits_r2/r2_gn_fixed.pt` (15.85M, calibrated from trained `r1_ctrl_s42` on 20 held-out clips; step-0 2-clip check `7.755 dB` vs `8.888 dB` ctrl) survived intact and verified loadable.
- Rebuilt oracle refit as low-memory `htd/ablation_oracle_r2.py` (`n_calib=2`, 1-clip scoring; peak RSS `2005 MB` < 2.5 GB). Refitted oracle using trained `r1_ctrl_s42` as teacher: `c_band=2.931, c_struct=1.811, p_struct=0.538`, R1 train RMS `0.051 dB`, LOO RMS `0.097 dB`.
- Committed all 6 Round 2 pre-training predictions (with 95% PIs) to `results/ablation/predictions.jsonl`.

### 2026-12-16 17:10 — Round 2 Plan & Rationale (Committed Before Renting)
Same `4,400` steps, `bs=6`, `lr=3e-4`, `warmup=440`, `SONGS=1800` (seed 2026) so Round 2 is directly comparable to Round 1:
1. `r2_ctrl_s44` (seed 44) & `r2_ctrl_s45` (seed 45): Control ×2 (Rule 2; increases total control seeds to 4 and narrows seed-noise `t_crit`).
2. `r2_tpool4_s44` (seed 44): 2nd seed for `tpool=4`, which was borderline (`-0.096 dB`) in R1. Oracle pred: `-0.112 dB` (`[-0.664, +0.441]`).
3. `r2_dec_no_bot2` (seed 44): Cut bottom 2 decoder DConvs (`L2,L3`: `("full","full","none","none")`) to price the other two decoder levels. Oracle pred: `-0.201 dB`; additive implied (`dec_none - dec_no_top2`): `-0.120 dB`.
4. `r2_ffn2x` (seed 44): Cut transformer FFN 4x -> 2x (1024 hidden). Oracle pred: `-0.110 dB`.
5. `r2_band_768` (seed 44): Cut frequency band to 768 bins (8.3 kHz). Oracle pred: `-0.232 dB`.
6. `r2_band_1536` (seed 44): Put back frequency band to 1536 bins (16.5 kHz). Oracle pred: `+0.194 dB`.
7. `r2_gn_fixed` (seed 44): Fixed-statistics GroupNorm in all DConvs, properly calibrated from trained `r1_ctrl_s42` (note: starts from 4400-step control + fine-tunes 4400 steps; will note step advantage clearly). Oracle pred: `-0.339 dB`.
Node choice: 8×RTX3090 at `$0.16` is currently unavailable (`$0.29/GPU·h = $2.32/h` only). Selecting `gentle-matrix-cf` (8×RTX5080 secure, `$0.22/GPU·h = $1.76/h`, 16 GB VRAM, 344 Mbps DL, unthrottled 360W) — faster training + faster corpus fetch -> est. `~35-40 min` (`~$1.05-$1.15`), preserving `~$1.90` for Round 3!

### 2026-12-16 17:56 — Round 2 Complete & Pod Terminated
- All 8 Round 2 arms completed `4,400` steps cleanly (`bs=6`, `SONGS=1800`, `eval_every=1100`, 50-clip `musdb30`) on `zesty-matrix-09` (`gentle-matrix-cf`, 8×RTX5080) and were pulled automatically (`43.8 min` run, `48 min` pod total @ `$1.76/h` ≈ `$1.40`).
- Terminated `zesty-matrix-09` immediately; `lium ps` empty; balance `$1.6834`.
- Round 2 `musdb30` (50 clips, fp32) results:
  - `r2_ctrl_s44`: `8.8588 dB`, `r2_ctrl_s45`: `8.7420 dB` -> Control mean `8.8004 dB`, spread `0.1168 dB`. Pooled R1+R2 seed SD = `0.0760 dB` (`df=2`; overall 4-seed SD = `0.0774 dB`, zero RTX3090 vs RTX5080 drift).
  - `r2_band_1536`: `9.0001 dB` (`+0.200 dB` vs R2 ctrl — matches `fullband_2048` `+0.203 dB` because Voc_FT bandwidth is 17.6 kHz; within `0.220 dB` of HTDemucs `9.22 dB`).
  - `r2_band_768`: `8.3683 dB` (`-0.432 dB` — significant real cost, `95% CI [-0.734, -0.130]`).
  - `r2_dec_no_bot2`: `8.6837 dB` (`-0.117 dB` — matches additive `dec_none - dec_no_top2 = -0.120 dB` within `0.003 dB`!).
  - `r2_tpool4_s44`: `8.6659 dB` (`-0.135 dB` vs R2 ctrl; 2-seed pooled delta `-0.115 dB`).
  - `r2_ffn2x`: `8.6522 dB` (`-0.148 dB` vs R2 ctrl).
  - `r2_gn_fixed`: `8.6769 dB` (`-0.123 dB` vs R2 ctrl; properly calibrated from trained control recovered well vs `-0.86 dB` from scratch).
- Round 2 pre-training oracle evaluation: `MAE = 0.091 dB`, `RMSE = 0.126 dB` (`6/6` inside 95% PI). Biggest errors: `band_768` (`-0.432` vs `-0.232`, err `-0.200 dB`) and `gn_fixed` (`-0.123` vs `-0.339`, err `+0.215 dB`). Additive baseline (n=2): `MAE = 0.011 dB`.

### 2026-12-16 17:59 — Round 3 Plan & Rationale (Committed Before Renting)
Refitted `quality_oracle.py` on all R1+R2 measurements (`c_band=11.041, p_band=0.749, c_struct=0.572, p_struct=0.277`, struct LOO RMS `0.110 dB`) and committed all 6 Round 3 pre-training predictions (both oracle and additive baseline with 95% PIs) to `results/ablation/predictions.jsonl`.
All 8 Round 3 arms have `dim_f = 1024`, same `4,400` steps, `bs=6`, `SONGS=1800` -> est. `~42 min` total (`~$1.23` on `8×RTX5080`, leaving `~$0.45` balance headroom so all weights copy off well before balance runs out):
1. `r3_ctrl_s46` (seed 46) & `r3_ctrl_s47` (seed 47): Control ×2 (Rule 2 -> 6 control seeds total, shrinks Welch `t_crit` substantially).
2. `r3_tpool1_s46` (seed 46): 2nd seed for `tpool=1` (`+0.009 dB` in R1) to confirm whether `tpool=2` is truly free vs `tpool=1`.
3. `r3_dec_no_bot2_s46` (seed 46): 2nd seed for `dec_no_bot2` (`-0.117 dB` in R2, borderline).
4. `r3_ffn2x_s46` (seed 46): 2nd seed for `ffn2x` (`-0.148 dB` in R2, borderline).
5. `r3_pair_tp4_ffn2x` (seed 46): Pair `tpool=4 + FFN 2x` (oracle `-0.151` vs additive `-0.264`).
6. `r3_pair_tp4_decbot2` (seed 46): Pair `tpool=4 + dec_no_bot2` (oracle `-0.195` vs additive `-0.232`).
7. `r3_pair_ffn2x_decbot2` (seed 46): Pair `FFN 2x + dec_no_bot2` (oracle `-0.181` vs additive `-0.265`).
Node: `gentle-matrix-cf` (8×RTX5080 secure, `$1.76/h`), `--ttl 52m --budget 1.55`.

### 2026-12-16 18:45 — Round 3 Complete & Pod Terminated (All 24 Training Runs Done!)
- All 8 Round 3 arms completed `4,400` steps cleanly on `golden-comet-bb` (`gentle-matrix-cf`, 8×RTX5080) and were copied off automatically (`45 min` pod total @ `$1.76/h` ≈ `$1.33`).
- Terminated `golden-comet-bb` immediately; confirmed `lium ps` empty; remaining balance `$0.3712` (total spent `$4.19` across 3 full 8-GPU rounds, 24 arms, 0 lost weights).
- Round 3 `musdb30` (50 clips, fp32) results:
  - `r3_ctrl_s46`: `8.7735 dB`, `r3_ctrl_s47`: `8.6878 dB` -> Control mean `8.7307 dB`, spread `0.0857 dB`.
  - Control 1-way ANOVA across all 3 rounds: `F=0.752, p=0.544` (zero round/GPU drift!). All 6 control seeds: `[8.769, 8.671, 8.859, 8.742, 8.774, 8.688]`, grand mean `8.7503 dB`, SD `0.0676 dB` (`df=5`); within-round pooled SD `0.0713 dB` (`df=3`).
  - `r3_tpool1_s46`: `8.7425 dB` (`+0.012 dB` vs R3 ctrl; 2-seed mean `+0.011 dB` -> `tpool=2` vs `tpool=1` is lossless!).
  - `r3_dec_no_bot2_s46`: `8.7228 dB` (`-0.008 dB` vs R3 ctrl; 2-seed mean `-0.062 dB`).
  - `r3_ffn2x_s46`: `8.6228 dB` (`-0.108 dB` vs R3 ctrl; 2-seed mean `-0.128 dB`).
  - `r3_pair_tp4_ffn2x`: `8.5970 dB` (`-0.134 dB` vs R3 ctrl; oracle pred `-0.151`, additive `-0.264` -> SUB-ADDITIVE!).
  - `r3_pair_tp4_decbot2`: `8.6136 dB` (`-0.117 dB` vs R3 ctrl; oracle pred `-0.195`, additive `-0.232` -> SUB-ADDITIVE!).
  - `r3_pair_ffn2x_decbot2`: `8.5599 dB` (`-0.171 dB` vs R3 ctrl; oracle pred `-0.181`, additive `-0.265` -> SUB-ADDITIVE!).
- Out-of-sample oracle vs additive on the 3 Round 3 pairs: Refitted Oracle MAE = `0.036 dB` vs Additive MAE = `0.113 dB`! Across all 12 R2+R3 pre-training predictions, Oracle MAE = `0.069 dB`, RMSE = `0.103 dB` (12/12 inside 95% PI).
- Next: run paired shuffled speed benchmarks (LiteRT.js WebGPU fp16, custom WebGPU engine, ORT CPU 4 threads) for all 15 unique architectures once host memory is comfortably above 2.5 GB available.

### 2026-12-16 18:55 — Resuming Speed Benchmarks After Export OOM
- At 18:53 PST during `fullband_2048` export (`onnx2tf`), the process tree exceeded the 3.5 GB cgroup cap (now 5 GB RAM + 2 GB swap). `ctrl` export had already completed and will be reused.
- Updated `src/htd_export.py` to explicitly `del` PyTorch/ONNX/ORT objects + `gc.collect()` before spawning `onnx2tf` (with `MALLOC_ARENA_MAX=2` and 2 TF threads). Resuming `ablation_bench.py` one export at a time.

### 2026-12-16 20:25 — Speed Benchmarks Complete & Final Report Written
- Completed 3-pass shuffled LiteRT.js WebGPU fp16 + 5-pass shuffled Custom WebGPU engine + 5-pass shuffled ORT CPU (4t) speed benchmarks across all 15 unique architectures (45 records in `results/ablation/speeds.jsonl`, all 44–58 dB fp16 SNR, 0 fallbacks).
- Control chunk latencies (7.78s audio): LiteRT.js WebGPU fp16 `392.6 ms` (`19.8×`), Custom WebGPU fp16 `161.1 ms` (`48.3×`), ORT CPU 4t `968.7 ms` (`8.0×`).
- Standout finding: properly calibrated `gn_fixed` saves `+162 ms` (`+41%`, `231 ms`) in LiteRT.js and `+22 ms` (`139 ms`) in Custom WebGPU — beating `dec_none` (`255 ms` / `140 ms`) on BOTH engines at a third of the quality cost (`+0.12` vs `+0.37 dB`).
- Finalized `results/ablation/analyze.py`, `results/ablation/analysis.json`, and one-page `results/ablation/README.md`.
- Verified `lium ps` has 0 active pods (`$0.3712` remaining balance).
