"""Package exported Voc_FT Pareto frontier models for Hugging Face upload.

Produces clean, minimal-download HF repo directories containing:
  - `config.json` (STFT / chunk / architecture metadata for any framework)
  - `README.md` (model card with measured 3-set uSDR and speed vs HTDemucs)
  - `model.tflite` (LiteRT WebGPU/NPU/CPU)
  - `model_fp16.onnx` (and optionally `model.onnx` if requested)

Usage:
    python src/package_hf.py --repo KTibow/Voc_FT_3x --export_dir dist/Voc_FT_3x \
        --meta configs/meta_3x.json --out_dir hf_staging/Voc_FT_3x [--push]
"""
import argparse
import json
import os
import shutil


def build_readme(repo_id: str, meta: dict) -> str:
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

# {repo_id}

{meta.get("summary", "Pruned and self-distilled UVR-MDX-NET-Voc_FT vocal separation model.")}

## Architecture & Audio Config
- **Base model:** UVR-MDX-NET-Voc_FT (TFC-TDF U-Net)
- **Sample rate:** 44,100 Hz (stereo)
- **STFT:** `n_fft = 7680`, `hop = 1024`, periodic Hann window, `center = True`
- **Input tensor:** `[1, 4, {meta["dim_f"]}, 512]` (stereo × real/imag, `{meta["band_khz"]} kHz` cutoff, `11.865 s` per chunk)
- **Recommended overlap:** `1.0` (no overlap required)
- **Output compensation:** `1.021`
- **Layout:** {meta.get("layout", "")}

## Quality & Speed (overlap = 1.0)
| Metric | Value |
|---|---|
| `musdb30` vocal uSDR | {meta.get("musdb30", "TBD")} dB |
| `cc30` vocal uSDR | {meta.get("cc30", "TBD")} dB |
| `splice30` vocal uSDR | {meta.get("splice30", "TBD")} dB |
| Public mean (`musdb30 + cc30`) | {meta.get("pub", "TBD")} dB |
| Speed vs HTDemucs (LiteRT.js WebGPU fp16) | {meta.get("speed_webgpu_htd", "TBD")} |

## Files
- `model.tflite` — LiteRT (TFLite) with `ntc` TDF layout for fast WebGPU (LiteRT.js) and NPU execution
- `model_fp16.onnx` — Compact fp16 ONNX (fp32 I/O) for ONNX Runtime / OpenVINO / DirectML / CoreML
- `config.json` — Machine-readable STFT and model parameters
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--export_dir", required=True)
    ap.add_argument("--meta", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--include_fp32_onnx", action="store_true")
    ap.add_argument("--push", action="store_true")
    a = ap.parse_args()

    meta = json.load(open(a.meta))
    os.makedirs(a.out_dir, exist_ok=True)

    config = {
        "architecture": "mdx_tfc_tdf_unet",
        "base_model": "UVR-MDX-NET-Voc_FT",
        "sample_rate": 44100,
        "channels": 2,
        "n_fft": 7680,
        "hop_length": 1024,
        "dim_f": int(meta["dim_f"]),
        "dim_t": 512,
        "chunk_samples": 1024 * 511,
        "compensate": 1.021,
        "recommended_overlap": 1.0,
        "layout": meta.get("layout", ""),
        "metrics": {k: meta[k] for k in ("musdb30", "cc30", "splice30", "pub", "Q3") if k in meta},
    }
    json.dump(config, open(os.path.join(a.out_dir, "config.json"), "w"), indent=2)
    open(os.path.join(a.out_dir, "README.md"), "w").write(build_readme(a.repo, meta))

    files = ["model.tflite", "model_fp16.onnx"]
    if a.include_fp32_onnx:
        files.append("model.onnx")
    for fn in files:
        src = os.path.join(a.export_dir, fn)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(a.out_dir, fn))

    print(f"Packaged {a.repo} -> {a.out_dir}: {sorted(os.listdir(a.out_dir))}")

    if a.push:
        from huggingface_hub import HfApi

        api = HfApi(token=os.environ.get("HF_TOKEN") or None)
        api.create_repo(repo_id=a.repo, repo_type="model", exist_ok=True)
        api.upload_folder(folder_path=a.out_dir, repo_id=a.repo, repo_type="model")
        print(f"Pushed {a.repo} to Hugging Face.")


if __name__ == "__main__":
    main()
