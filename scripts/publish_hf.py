"""Stage the Dichroic model repos from results/models.json and (with --push) upload them to Hugging Face.

    uv run --no-project --with matplotlib python src/plot_frontier.py --cards hf_staging
    uv run --no-project --with matplotlib python src/plot_anatomy.py --cards hf_staging
    uv run --no-project --with huggingface_hub python scripts/publish_hf.py [--push] [--cards-only]

--cards-only uploads README.md, the two charts and config.json without re-sending the weights.
"""
import json
import os
import re
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DIST = os.path.join(ROOT, "dist")
STAGE = os.path.join(ROOT, "hf_staging")
GITHUB = "https://github.com/KTibow/dichroic"
WEIGHTS = ("model.tflite", "model_fp16.onnx")
CHARTS = {"frontier.png": "plot_frontier.py", "anatomy.png": "plot_anatomy.py"}
FULL_H0 = 384

UNET = ("Voc_FT is a U-Net. It reads a song as a spectrogram, a picture of the sound with time running across and "
        "pitch running up, and passes it down through six levels, each seeing the picture at half the detail of the "
        "one above, then back up to draw the vocals at full detail. Each level is a stack of small filters (its "
        "channels) that slide over the picture, plus a TDF block that looks across every frequency at once, where a "
        "filter only sees a small patch. Each level down has a quarter as much picture to look at, so the top two "
        "levels do about three quarters of the work, and that's where cuts pay off.")


def l0_widths(layout):
    """Top-level channels on the way down and on the way up, from a layout's `L0 a/b/c/d`."""
    a, _, c, _ = (int(v) for v in re.search(r"L0 (\d+)/(\d+)/(\d+)/(\d+)", layout).groups())
    return a, c


def how_made(m, full, htd):
    alt = "What the faster Dichroic models cut from Voc_FT" if m["run"] is None else f"What {m['short']} cut from Voc_FT"
    img = f"![{alt}](https://huggingface.co/{m['repo']}/resolve/main/anatomy.png)"
    if m["run"] is None:
        return (f"{img}\n\nThis is Voc_FT itself, with its own weights; only the file format is new. The picture "
                f"shows what the faster Dichroic models cut from it.\n\n{UNET}\n")

    band, k = m["band_khz"], m["dim_f"]
    slim = m["layout"].split(": ", 1)[-1].split(", L0 TDF")[0] != full["layout"].split(": ", 1)[-1].split(", L0 TDF")[0]
    share = {2048: "a third less", 1536: "half as much"}[k]
    cuts = [f"- **A lower ceiling.** It listens up to {band} kHz instead of Voc_FT's 17.6, so every level has {share} "
            f"spectrogram to work through. Everything above {band} kHz goes to the instrumental, so the vocals lose "
            f"the airiest part of breaths and S sounds."
            + (" Speech recognition and lyric alignment throw away everything above 8 kHz anyway." if k == 1536 else "")
            + ("" if slim else " Apart from that, it's Voc_FT layer for layer.")]
    if slim:
        down, up = l0_widths(m["layout"])
        top = (f"from 48 to {down} both ways" if down == up else
               f"from 48 to {down} on the way down" + (f" and {up} on the way up" if up < 48 else ""))
        cuts.append(f"- **Fewer channels.** The four deepest levels go from 144–288 channels to 96–144, the second "
                    f"level keeps all 96, and the top level goes {top}.")
    h0 = re.search(r"h0=(\d+)", m["layout"])
    if h0 is None:
        cuts.append("- **No TDF at the top.** The top level's two TDF blocks, the most expensive ones because they "
                    "work on the full-detail picture, are gone. The five levels below keep theirs.")
    elif int(h0.group(1)) < FULL_H0:
        h = int(h0.group(1))
        cuts.append(f"- **Smaller TDFs at the top.** The top level's two TDF blocks, the most expensive ones because "
                    f"they work on the full-detail picture, are squeezed to 1/{FULL_H0 // h} the "
                    f"size: inside, they pass the spectrum through {h} values instead of 384.")
    if slim:
        cuts.append("- **Nothing 40 wide.** On the Adreno GPU in Snapdragon X1 Elite laptops, layers exactly 40 "
                    "channels wide broke WebGPU, so the slimming steps around that number.")

    return f"""{img}

{UNET}

{m["short"]} makes {"these cuts" if len(cuts) > 1 else "one cut"}:

{chr(10).join(cuts)}

Altogether it does {m["gmac"] / full["gmac"]:.0%} of Voc_FT's arithmetic, and on our test GPU it runs \
{m["x_rt"] / full["x_rt"]:.1f}× as fast. Freshly cut, it started out well behind Voc_FT. It then trained for \
{m["steps"] // 1000}k steps (about 3 hours on one AMD MI355X) to imitate the full Voc_FT, run on the same clips \
alongside it, and won most of that back: it ends {full["pub"] - m["pub"]:.1f} dB below Voc_FT and still \
{m["pub"] - htd["pub"]:.1f} dB above HTDemucs.
"""


def mb(path):
    return os.path.getsize(path) / 1e6


def build_readme(m, htd, out_dir, models):
    repo, short = m["repo"], m["short"]
    onnx_mb, tfl_mb = mb(os.path.join(out_dir, "model_fp16.onnx")), mb(os.path.join(out_dir, "model.tflite"))
    k = m["dim_f"]
    full = next(x for x in models if x["run"] is None)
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

{how_made(m, full, htd)}"""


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
        for png, script in CHARTS.items():
            if not os.path.exists(os.path.join(out_dir, png)):
                sys.exit(f"missing {out_dir}/{png}: run src/{script} --cards {STAGE} first")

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
                allow_patterns=["README.md", "config.json", *CHARTS] if cards_only else None,
                commit_message="Update model card and charts" if cards_only else f"Upload {m['short']}",
            )
            print(f"[pushed] https://huggingface.co/{m['repo']}", flush=True)


if __name__ == "__main__":
    main()
