# Dichroic: Voc_FT Vocal Separation Pareto Frontier

A clean, reproducible speed/quality Pareto frontier distilled from **UVR-MDX-NET-Voc_FT** to beat **HTDemucs** across WebGPU (LiteRT.js), CPU, and NPU targets—at up to **5× HTDemucs speed** with zero overlap (`overlap=1.0`).

## Why Voc_FT + LiteRT?
- Full **Voc_FT** beats **HTDemucs** on every vocal separation benchmark (`13.54 dB` vs `11.41 dB` public uSDR on `musdb30 + cc30`, plus strong generalization on real Splice a cappellas).
- Converted to **LiteRT** (`onnx2tf` + per-frame `ntc` TDF transpose rewrite) and run on **WebGPU (fp16)** without overlap, full Voc_FT is already natively faster than HTDemucs.
- By combining **frequency band cutting** (11.8 kHz / 8.8 kHz), **structured channel pruning** (keeping the critical L0 residual path at 48 channels and avoiding 40-wide layers that break Adreno WebGPU and waste NPU padding), **TDF compression/removal**, and **online self-distillation toward full Voc_FT**, we build a 1×–5× ladder where every rung beats HTDemucs on quality.

## Architecture Ladder (8-GPU MI355X Lineup)

| Rung | Design | Band `K` | L0 (`e/r/d/o`) | L0 TDF | Target Speed (× HTD) |
|---|---|---|---|---|---|
| **1×** | `Voc_FT` (teacher) | 3072 (17.6 kHz) | `48/48/48/48` | 384 | ~1.1× |
| **2×** | `2x_p100_K2048` | 2048 (11.8 kHz) | `48/48/48/48` | 384 | ~2.0× |
| **3×** | `3x_G2_K2048` | 2048 (11.8 kHz) | `32/48/48/32` | 96 | ~2.9× |
| **4×** | `4x_G2_K1536` | 1536 (8.8 kHz) | `32/48/48/32` | 96 | ~3.9× |
| **5×** | `5x_K1536_e16_noL0TDF` | 1536 (8.8 kHz) | `16/48/32/16` | removed | ~5.2× |

Four additional challengers run in parallel on GPUs 4–7 of the 8× MI355X node (`3x_G2_K2048_h48`, `4x_G2_K1536_h48`, `4x_K2048_d32_noL0TDF`, `5x_K1536_d32_noL0L1TDF`) to verify every design dial directly in training.

## Recipe
1. **Initialization:** Sequential ridge least-squares (LS) refit of pruned Voc_FT graphs on 8 public calibration crops (keeping parent BatchNorm statistics frozen).
2. **Self-distillation ([`src/distill.py`](src/distill.py)):**
   - Online full `Voc_FT` teacher on every augmented/remixed crop (gain, stereo swap, polarity, 30% vocal-over-other-accompaniment remix).
   - Loss: waveform L1 on the kept `K` frequency bins.
   - Optimizer: AdamW (`lr=1e-4`, cosine schedule with 300-step warmup, `wd=0`, `betas=(0.9, 0.99)`), EMA `0.999`, frozen BatchNorm.
   - Corpus: streaming 16 s stereo excerpts from `KTibow/lyric-asr-audio` ([`src/fetch_corpus.py`](src/fetch_corpus.py)).
3. **Evaluation ([`src/eval_sets.py`](src/eval_sets.py)):** Global uSDR at `overlap=1.0` across 50 clips each of `musdb30`, `cc30`, and `splice30`.
4. **Export ([`src/export_litert.py`](src/export_litert.py)):** Static simplified ONNX (fp32 & fp16) + LiteRT `.tflite` with `ntc` TDF layout ([`src/tfltdf.py`](src/tfltdf.py)) for fast WebGPU/NPU execution.

## Repository Layout
- `configs/` — oracle candidate specs (`oracle_48w.json`) and 8-GPU training lineup (`lineup_8gpu.json`)
- `src/` — self-contained training, corpus streaming, evaluation, and ONNX/LiteRT export scripts
- `scripts/` — staging (`stage_bundle.sh`) and 8× MI355X launcher (`launch_mi355x.sh`)
- `results/` — logged oracle predictions, training metrics, 3-set uSDR evaluations, and device speedups

## Reproducing
```bash
# 1. Stage self-contained bundle (code + teacher + LS inits + eval sets)
bash scripts/stage_bundle.sh

# 2. On an 8x MI355X (ROCm) or 8x CUDA node with HF_TOKEN in .env:
tar -xf dichroic_mi355x.tar
bash scripts/launch_mi355x.sh
```
