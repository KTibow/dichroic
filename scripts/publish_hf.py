"""Package and push all 6 Dichroic Voc_FT Pareto frontier models to Hugging Face."""
import json
import os
import shutil
import sys

from huggingface_hub import HfApi

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DIST = os.path.join(ROOT, "dist")
STAGE = os.path.join(ROOT, "hf_staging")

MODELS = [
    {
        "repo": "KTibow/Voc_FT_litert",
        "dist": "Voc_FT_litert",
        "summary": "UVR-MDX-NET-Voc_FT (1× full band, 17.6 kHz) exported to LiteRT (`ntc` TDF layout for WebGPU/NPU) and compact fp16 ONNX.",
        "dim_f": 3072,
        "band_khz": 17.6,
        "layout": "Full Voc_FT: L0 48/48/48/48, L1 96/96, L2–L5 144/192/240/288, L0 TDF h0=384",
        "musdb30": 11.221,
        "cc30": 15.864,
        "pub": 13.543,
        "speed_webgpu_htd": "1.32× HTDemucs (5.28× RT, 2248 ms/chunk, 43.55 dB fp16 SNR)",
        "peak_mb": 990,
    },
    {
        "repo": "KTibow/Voc_FT_2x",
        "dist": "Voc_FT_2x",
        "summary": "2× speed Voc_FT vocal separator: pure 11.8 kHz band cut (`K=2048`), full widths, self-distilled toward online Voc_FT for 44k steps.",
        "dim_f": 2048,
        "band_khz": 11.8,
        "layout": "Pure band cut: L0 48/48/48/48, L1 96/96, L2–L5 144/192/240/288, L0 TDF h0=384",
        "musdb30": 11.080,
        "cc30": 15.363,
        "splice30": 11.806,
        "pub": 13.221,
        "Q3": 12.750,
        "speed_webgpu_htd": "1.92× HTDemucs (7.91× RT, 1500 ms/chunk, 46.15 dB fp16 SNR)",
        "peak_mb": 891,
    },
    {
        "repo": "KTibow/Voc_FT_3x",
        "dist": "Voc_FT_3x_h48",
        "summary": "3× speed Voc_FT vocal separator (`G2_K2048_h48`): 11.8 kHz band, 48-wide L0 residual/decoder (no 40-wide layers), `h0=48`, self-distilled for 47.6k steps.",
        "dim_f": 2048,
        "band_khz": 11.8,
        "layout": "G2_K2048_h48: L0 32/48/48/32, L1 96/96, p70 deep (104/96/120/144), L0 TDF h0=48",
        "musdb30": 10.561,
        "cc30": 14.839,
        "splice30": 10.946,
        "pub": 12.700,
        "Q3": 12.115,
        "speed_webgpu_htd": "2.81× HTDemucs (11.45× RT, 1036 ms/chunk, 45.32 dB fp16 SNR)",
        "peak_mb": 682,
    },
    {
        "repo": "KTibow/Voc_FT_4x",
        "dist": "Voc_FT_4x",
        "summary": "4× speed Voc_FT vocal separator (`K2048_d32_noL0TDF`): keeps full 11.8 kHz band while dropping L0 TDF, self-distilled for 50k steps. Beats HTDemucs by +0.94 dB at 3.44× speed.",
        "dim_f": 2048,
        "band_khz": 11.8,
        "layout": "K2048_d32_noL0TDF: L0 32/48/32/32, L1 96/96, p70 deep (104/96/120/144), no L0 TDF",
        "musdb30": 10.219,
        "cc30": 14.471,
        "splice30": 10.630,
        "pub": 12.345,
        "Q3": 11.773,
        "speed_webgpu_htd": "3.44× HTDemucs (13.67× RT, 868 ms/chunk, 45.47 dB fp16 SNR)",
        "peak_mb": 648,
    },
    {
        "repo": "KTibow/Voc_FT_4x_8k",
        "dist": "Voc_FT_4x_8k",
        "summary": "4× speed 8.8 kHz Voc_FT vocal separator (`G2_K1536`): tailored for 16 kHz ASR / lyric alignment (where frequencies >8 kHz are discarded), self-distilled for 50k steps.",
        "dim_f": 1536,
        "band_khz": 8.8,
        "layout": "G2_K1536: L0 32/48/48/32, L1 96/96, p70 deep (104/96/120/144), L0 TDF h0=96",
        "musdb30": 10.045,
        "cc30": 13.885,
        "splice30": 10.608,
        "pub": 11.965,
        "Q3": 11.513,
        "speed_webgpu_htd": "3.63× HTDemucs (14.78× RT, 803 ms/chunk, 45.90 dB fp16 SNR)",
        "peak_mb": 655,
    },
    {
        "repo": "KTibow/Voc_FT_5x",
        "dist": "Voc_FT_5x",
        "summary": "5× speed Voc_FT vocal separator (`K1536_e16_noL0TDF`): 8.8 kHz band, slim L0 (`16/48/32/16`), no L0 TDF, self-distilled for 50k steps. Beats HTDemucs (`11.41 dB`) by +0.20 dB at 5.0× speed (20× realtime) in 16 MB.",
        "dim_f": 1536,
        "band_khz": 8.8,
        "layout": "K1536_e16_noL0TDF: L0 16/48/32/16, L1 96/96, p70 deep (104/96/120/144), no L0 TDF",
        "musdb30": 9.729,
        "cc30": 13.486,
        "splice30": 9.872,
        "pub": 11.607,
        "Q3": 11.029,
        "speed_webgpu_htd": "4.99× HTDemucs (20.01× RT, 593 ms/chunk, 44.52 dB fp16 SNR)",
        "peak_mb": 653,
    },
]


def build_readme(m: dict) -> str:
    sp_row = f"| `splice30` vocal uSDR | {m['splice30']:.3f} dB |\n" if "splice30" in m else ""
    q3_row = f"| 3-set mean (`Q3`, 150 clips) | **{m['Q3']:.3f} dB** |\n" if "Q3" in m else ""
    return f"""---
license: mit
tags:
  - audio-source-separation
  - vocal-separation
  - mdx-net
  - litert
  - onnx
  - webgpu
---

# {m["repo"]}

{m["summary"]}

Part of the **Dichroic** Voc_FT Pareto frontier ([GitHub: KTibow/dichroic](https://github.com/KTibow/dichroic)): cleanly beating **HTDemucs** (`11.41 dB` public uSDR, `1.00×`) from `1.3×` to `5.0×` speed with zero overlap (`overlap = 1.0`).

## Architecture & Audio Config
- **Base model:** UVR-MDX-NET-Voc_FT (TFC-TDF U-Net)
- **Sample rate:** 44,100 Hz (stereo)
- **STFT:** `n_fft = 7680`, `hop = 1024`, periodic Hann window, `center = True`
- **Input / output tensor:** `[1, 4, {m["dim_f"]}, 512]` (stereo × real/imag, `{m["band_khz"]} kHz` cutoff, `11.865 s` per chunk)
- **Recommended overlap:** `1.0` (disable overlap)
- **Output compensation:** `1.021`
- **Layout:** `{m["layout"]}` (zero 40-wide layers — Adreno WebGPU & NPU friendly)

## Measured Quality & Speed (`overlap = 1.0`)
| Metric | Value |
|---|---|
| `musdb30` vocal uSDR (50 clips) | {m["musdb30"]:.3f} dB |
| `cc30` vocal uSDR (50 clips) | {m["cc30"]:.3f} dB |
{sp_row}| Public mean (`musdb30 + cc30`, 100 clips) | **{m["pub"]:.3f} dB** *(HTDemucs: 11.41 dB)* |
{q3_row}| LiteRT.js WebGPU fp16 speed (minibot Vega 8) | **{m["speed_webgpu_htd"]}** |
| Peak WebGPU process memory | ~{m["peak_mb"]} MB *(HTDemucs: ~1614 MB)* |

## Files
- `model.tflite` — LiteRT (TFLite) with `ntc` TDF layout for fast WebGPU (`LiteRT.js`, `precision: "fp16"`) and NPU execution
- `model_fp16.onnx` — Compact fp16 ONNX (fp32 I/O) for ONNX Runtime / OpenVINO / DirectML / CoreML
- `config.json` — Machine-readable STFT, chunking, and metric metadata
"""


def main():
    push = "--push" in sys.argv
    api = HfApi(token=os.environ.get("HF_TOKEN") or None) if push else None
    os.makedirs(STAGE, exist_ok=True)

    for m in MODELS:
        short = m["repo"].split("/")[-1]
        out_dir = os.path.join(STAGE, short)
        if os.path.exists(out_dir):
            shutil.rmtree(out_dir)
        os.makedirs(out_dir)

        cfg = {
            "architecture": "mdx_tfc_tdf_unet",
            "base_model": "UVR-MDX-NET-Voc_FT",
            "repo_id": m["repo"],
            "sample_rate": 44100,
            "channels": 2,
            "n_fft": 7680,
            "hop_length": 1024,
            "dim_f": m["dim_f"],
            "dim_t": 512,
            "chunk_samples": 1024 * 511,
            "band_khz": m["band_khz"],
            "compensate": 1.021,
            "recommended_overlap": 1.0,
            "layout": m["layout"],
            "metrics": {k: m[k] for k in ("musdb30", "cc30", "splice30", "pub", "Q3", "peak_mb") if k in m},
            "webgpu_speed": m["speed_webgpu_htd"],
        }
        json.dump(cfg, open(os.path.join(out_dir, "config.json"), "w"), indent=2)
        open(os.path.join(out_dir, "README.md"), "w").write(build_readme(m))

        src_dir = os.path.join(DIST, m["dist"])
        for fn in ("model.tflite", "model_fp16.onnx"):
            shutil.copy2(os.path.join(src_dir, fn), os.path.join(out_dir, fn))

        sizes = {fn: f"{os.path.getsize(os.path.join(out_dir, fn))/1e6:.1f}MB" for fn in ("model.tflite", "model_fp16.onnx")}
        print(f"[stage] {m['repo']:24s} -> {sizes}", flush=True)

        if push:
            api.create_repo(repo_id=m["repo"], repo_type="model", exist_ok=True)
            api.upload_folder(
                folder_path=out_dir,
                repo_id=m["repo"],
                repo_type="model",
                commit_message=f"Upload {short} (LiteRT ntc .tflite + fp16 ONNX + config + benchmarks)",
            )
            print(f"[pushed] https://huggingface.co/{m['repo']}", flush=True)


if __name__ == "__main__":
    main()
