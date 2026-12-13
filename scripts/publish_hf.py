"""Stage the Dichroic model repos from results/models.json and (with --push) upload them to Hugging Face.

    uv run --no-project --with matplotlib python src/plot_frontier.py --cards hf_staging
    uv run --no-project --with huggingface_hub python scripts/publish_hf.py [--push] [--cards-only]

--cards-only uploads README.md, frontier.png and config.json without re-sending the weights.
"""
import json
import os
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DIST = os.path.join(ROOT, "dist")
STAGE = os.path.join(ROOT, "hf_staging")
GITHUB = "https://github.com/KTibow/dichroic"
WEIGHTS = ("model.tflite", "model_fp16.onnx")


def mb(path):
    return os.path.getsize(path) / 1e6


def build_readme(m, htd, out_dir, models):
    repo, short = m["repo"], m["short"]
    onnx_mb, tfl_mb = mb(os.path.join(out_dir, "model_fp16.onnx")), mb(os.path.join(out_dir, "model.tflite"))
    k = m["dim_f"]
    trained = (f"Pruned from Voc_FT's weights, then distilled toward the full Voc_FT for {m['steps'] // 1000}k steps "
               f"(about 3 hours on one AMD MI355X).") if m["steps"] else \
              "Voc_FT's own weights, unchanged; only the file format is new."
    pts = sorted(models, key=lambda x: x["x_htd"])
    i = pts.index(m)
    near = []
    if i > 0:
        near.append(f"[{pts[i - 1]['short']}](https://huggingface.co/{pts[i - 1]['repo']}) is cleaner")
    if i + 1 < len(pts):
        near.append(f"[{pts[i + 1]['short']}](https://huggingface.co/{pts[i + 1]['repo']}) is faster")
    neighbors = (" Next to it on the frontier, " + " and ".join(near) + ".") if near else ""
    return f"""---
license: mit
pipeline_tag: audio-to-audio
tags:
  - audio-source-separation
  - vocal-separation
  - mdx-net
  - litert
  - onnx
  - webgpu
---

# {short}

{m["summary"]}

![{short} on the Dichroic frontier, against HTDemucs](https://huggingface.co/{repo}/resolve/main/frontier.png)

Part of [Dichroic]({GITHUB}), a series of vocal separators built from UVR-MDX-NET Voc_FT. Every model in it is faster and cleaner than HTDemucs.{neighbors}

| | {short} | HTDemucs |
|---|---:|---:|
| Speed | **{m["x_rt"]:.1f}× realtime** ({m["x_htd"]:.2f}× HTDemucs) | {htd["x_rt"]:.1f}× realtime |
| Vocal SDR | **{m["pub"]:.2f} dB** | {htd["pub"]:.2f} dB |
| Peak memory | {m["peak_mb"]} MB | {htd["peak_mb"]} MB |

Speed is LiteRT.js on WebGPU in fp16, on the Radeon Vega 8 iGPU of a Ryzen 5 3501U, with no overlap. Vocal SDR is the
average over 50 MUSDB18-HQ excerpts and 50 ccMixter a cappellas mixed over MUSDB18-HQ accompaniments.

## Files

- `model.tflite` ({tfl_mb:.0f} MB): LiteRT, for LiteRT.js on WebGPU (`precision: "fp16"`) and for NPUs. Input and output `[1, {k}, 512, 4]`.
- `model_fp16.onnx` ({onnx_mb:.0f} MB): fp16 weights with fp32 inputs and outputs, for ONNX Runtime, OpenVINO, DirectML or CoreML. Input and output `[1, 4, {k}, 512]`.
- `config.json`: the settings and measurements on this page, machine-readable.

## Running it

The model maps a mixture's spectrogram to the vocals' spectrogram. Around it:

1. Take 44.1 kHz stereo audio in chunks of 523,264 samples (11.9 s). Don't overlap them.
2. STFT each channel: `n_fft = 7680`, `hop = 1024`, periodic Hann window, `center = True`. Keep the lowest {k} bins ({m["band_khz"]} kHz).
3. Stack as `[left real, left imag, right real, right imag]` and run the model.
4. Unstack the output the same way, zero-pad back to 3,841 bins, inverse STFT, and multiply by 1.021.

The instrumental is the mixture minus the vocals. [`src/vocft_core.py`]({GITHUB}/blob/main/src/vocft_core.py) does all of this in PyTorch.

## How it was made

{trained} Layer widths: {m["layout"].split(": ", 1)[-1]}. None are 40 wide, which breaks WebGPU on Adreno GPUs such as the Snapdragon X1 Elite's.
"""


def main():
    push = "--push" in sys.argv
    cards_only = "--cards-only" in sys.argv
    data = json.load(open(os.path.join(ROOT, "results/models.json")))
    htd = data["htdemucs"]
    api = None
    if push:
        from huggingface_hub import HfApi
        api = HfApi()

    for m in data["models"]:
        out_dir = os.path.join(STAGE, m["short"])
        os.makedirs(out_dir, exist_ok=True)
        for fn in WEIGHTS:
            dst = os.path.join(out_dir, fn)
            if not os.path.exists(dst):
                shutil.copy2(os.path.join(DIST, m["dist"], fn), dst)
        if not os.path.exists(os.path.join(out_dir, "frontier.png")):
            sys.exit(f"missing {out_dir}/frontier.png: run src/plot_frontier.py --cards {STAGE} first")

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
            "metrics": {k: m[k] for k in ("musdb30", "cc30", "splice30", "pub", "peak_mb") if k in m},
            "webgpu": {"x_htdemucs": m["x_htd"], "x_realtime": m["x_rt"], "ms_per_chunk": m["ms_chunk"],
                       "fp16_snr_db": m["fp16_snr"]},
        }
        with open(os.path.join(out_dir, "config.json"), "w") as f:
            json.dump(cfg, f, indent=2, ensure_ascii=False)
            f.write("\n")
        with open(os.path.join(out_dir, "README.md"), "w") as f:
            f.write(build_readme(m, htd, out_dir, data["models"]))
        print(f"[stage] {m['repo']}", flush=True)

        if push:
            api.create_repo(repo_id=m["repo"], repo_type="model", exist_ok=True)
            api.upload_folder(
                folder_path=out_dir,
                repo_id=m["repo"],
                repo_type="model",
                allow_patterns=["README.md", "frontier.png", "config.json"] if cards_only else None,
                commit_message="Update model card and frontier chart" if cards_only else f"Upload {m['short']}",
            )
            print(f"[pushed] https://huggingface.co/{m['repo']}", flush=True)


if __name__ == "__main__":
    main()
