# Dichroic: Voc_FT Vocal Separation Pareto Frontier

A clean, reproducible speed/quality Pareto frontier distilled from **UVR-MDX-NET-Voc_FT** to beat **HTDemucs** across WebGPU (LiteRT.js), CPU, and NPU targets—at up to **5× HTDemucs speed (20× realtime)** with zero overlap (`overlap = 1.0`).

![Pareto Frontier](results/pareto_frontier.png)

## Published Models (Hugging Face)

Every model is published with `model.tflite` (LiteRT `ntc` TDF layout for fast WebGPU/NPU), `model_fp16.onnx` (compact fp16 ONNX with fp32 I/O), `config.json`, and measured benchmarks. All models use **zero 40-wide layers** (Adreno WebGPU & NPU friendly) and run **`fully: true` on WebGPU** with `43.5–46.2 dB` fp16 parity against fp32 ORT.

| Hugging Face Repo | Design | Band | Size (`.tflite` / `fp16.onnx`) | WebGPU (`× HTD` / `× RT`) | Peak RAM | `musdb30` | `cc30` | `splice30` | **`pub`** | **`Q3`** |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *HTDemucs (ref)* | 4-stem HTDemucs | — | ~210 MB | `1.00×` (4.04× RT) | ~1614 MB | — | — | — | **11.41** | — |
| [`KTibow/Voc_FT_litert`](https://huggingface.co/KTibow/Voc_FT_litert) | Full Voc_FT | 17.6 kHz (`3072`) | 64 / 33 MB | **1.32×** (5.28× RT) | ~990 MB | 11.22 | 15.86 | — | **13.54** | — |
| [`KTibow/Voc_FT_2x`](https://huggingface.co/KTibow/Voc_FT_2x) | Pure band cut | 11.8 kHz (`2048`) | 56 / 29 MB | **1.92×** (7.91× RT) | ~891 MB | 11.08 | 15.36 | 11.81 | **13.22** | **12.75** |
| [`KTibow/Voc_FT_3x`](https://huggingface.co/KTibow/Voc_FT_3x) | `G2_K2048_h48` (`32/48/48/32`, `h0=48`) | 11.8 kHz (`2048`) | 19 / 9.5 MB | **2.81×** (11.45× RT) | ~682 MB | 10.56 | 14.84 | 10.95 | **12.70** | **12.12** |
| [`KTibow/Voc_FT_4x`](https://huggingface.co/KTibow/Voc_FT_4x) | `K2048_d32_noL0TDF` (`32/48/32/32`, no L0 TDF) | 11.8 kHz (`2048`) | 18 / 8.7 MB | **3.44×** (13.67× RT) | ~648 MB | 10.22 | 14.47 | 10.63 | **12.35** | **11.77** |
| [`KTibow/Voc_FT_4x_8k`](https://huggingface.co/KTibow/Voc_FT_4x_8k) | `G2_K1536` (`32/48/48/32`, `h0=96`, ASR-focused) | 8.8 kHz (`1536`) | 19 / 9.4 MB | **3.63×** (14.78× RT) | ~655 MB | 10.05 | 13.89 | 10.61 | **11.97** | **11.51** |
| [`KTibow/Voc_FT_5x`](https://huggingface.co/KTibow/Voc_FT_5x) | `K1536_e16_noL0TDF` (`16/48/32/16`, no L0 TDF) | 8.8 kHz (`1536`) | 16 / 8.2 MB | **4.99×** (20.01× RT) | ~653 MB | 9.73 | 13.49 | 9.87 | **11.61** | **11.03** |

*Speeds measured on minibot (Ryzen 5 3501U / Vega 8 iGPU) in LiteRT.js WebGPU fp16, median of 3 shuffled passes against HTDemucs (`overlap = 1.0`). Quality is global uSDR (`overlap = 1.0`) over 50 clips each of `musdb30`, `cc30`, and `splice30`.*

## Training Curves (8× AMD Instinct MI355X, ~3.0 h)

![Training Curves](results/training_curves.png)

All 8 models in [`configs/lineup_8gpu.json`](configs/lineup_8gpu.json) trained simultaneously for 44k–50k steps (~3.0 h total wall time on a single 8× MI355X node, ~\$77 compute) on **15,959 stereo 16 s excerpts** streamed from `KTibow/lyric-asr-audio`.

### Key Findings
1. **48-wide beats 40-wide:** Replacing 40-wide L0 decoder layers with 48-wide (`G2`) improved oracle SNR (`11.94` vs `11.85 dB` at `K=1536`), eliminated Adreno WebGPU failures, and improved NPU channel alignment.
2. **Keeping 11.8 kHz by dropping L0 TDF wins 4×:** `4x_K2048_d32_noL0TDF` (`12.35 dB pub`, `11.77 Q3`) beat the 8.8 kHz `G2_K1536` (`11.97 dB pub`, `11.51 Q3`) by **+0.38 dB** at nearly the same WebGPU speed (`3.44×` vs `3.63×`) and even beat prior `p70_k1536` (`12.12 dB`). Both are published (`Voc_FT_4x` for full music/karaoke, `Voc_FT_4x_8k` for 16 kHz ASR/lyrics).
3. **5× beats HTDemucs:** `Voc_FT_5x` (`16/48/32/16`, no L0 TDF, 8.8 kHz) hits **4.99× HTDemucs (20.0× realtime)** at **11.61 dB pub** (+0.20 dB above HTDemucs's 11.41 dB) in just 16 MB. Removing the L1 TDF as well (`5x_K1536_d32_noL0L1TDF`) dropped quality to `11.09 dB` (below HTDemucs), confirming L1 TDF is essential.
4. **ROCm MI355X note:** Setting `torch.backends.cudnn.benchmark = False` with `MIOPEN_FIND_MODE=FAST` and per-GPU `MIOPEN_USER_DB_PATH` avoids MIOpen exhaustive-search SQLite lock contention across 8 processes and achieves `0.18–0.25 s/step` (`bs=4`, online fp16 Voc_FT teacher + bf16 student).

## Repository Layout
- `configs/` — oracle candidate specs (`oracle_48w.json`) and 8-GPU training lineup (`lineup_8gpu.json`)
- `src/` — self-contained training (`distill.py`), corpus streaming (`fetch_corpus.py`), evaluation (`eval_sets.py`), ONNX/LiteRT `ntc` export (`export_litert.py`, `tfltdf.py`), and plotting (`plot_curves.py`, `plot_pareto.py`)
- `scripts/` — MI355X staging/launch (`stage_bundle.sh`, `launch_mi355x.sh`), batch export (`export_all.sh`), WebGPU benchmark (`bench_webgpu.sh`), and HF publishing (`publish_hf.py`)
- `results/` — oracle results, full training logs (`results/logs/`), WebGPU benchmarks (`webgpu_bench.json`), Pareto summary, and charts
