"""Stage the Dichroic model repos from results/models.json and (with --push) upload them to Hugging Face.

    uv run --no-project --with matplotlib python src/plot_devices.py --cards hf_staging
    uv run --no-project --with matplotlib python src/plot_anatomy.py --cards hf_staging
    uv run --no-project --with matplotlib python src/plot_anatomy_htd.py --cards hf_staging
    uv run --no-project --with matplotlib python src/plot_og.py --cards hf_staging
    uv run --no-project --with huggingface_hub python scripts/publish_hf.py [--push] [--cards-only]

--cards-only uploads README.md, the charts, the link preview and config.json without re-sending the weights.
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
CHARTS = {"frontier.png": "plot_devices.py", "anatomy.png": "plot_anatomy.py", "og.png": "plot_og.py"}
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
alongside it, and won most of that back: it ends {full["musdb30"] - m["musdb30"]:.1f} dB below Voc_FT and still \
{m["musdb30"] - htd["musdb30"]:.1f} dB above HTDemucs.
"""


def mb(path):
    return os.path.getsize(path) / 1e6


def how_made_htd(m, htd):
    if m["dec_dconv"]:
        polished = m["short"] in ("HTD_16k", "HTD_11k")
        cuts = f"""- **Folded normalization.** In the top two levels, the DConvs (small filters that run along time) normalize with
  fixed statistics, so that step folds into the convolution before it. On WebGPU that's about 40% faster, for about 0.1 dB.

It keeps all of HTDemucs's DConvs. The first HTD models dropped the decoder's, and that cost them 0.4 dB."""
        trained = ("It learned to copy UVR-MDX-NET Voc_FT, a cleaner model than HTDemucs: 15,000 steps as is, 15,000 more "
                   "with its normalization folded" + (", then 4,500 at a low learning rate on songs it hadn't seen" if polished else "") +
                   ", on rented RTX 3090s.")
    else:
        cuts = ("- **Fewer DConvs.** These small filters run along time. All of the decoder's are gone"
                + (" and half of the encoder's" if m["dconv"] == 1 else "") + ".")
        trained = "It then trained for two hours on an RTX 3090 to copy UVR-MDX-NET Voc_FT, a cleaner model than HTDemucs."
    return f"""![What {m["short"]} cut from HTDemucs](https://huggingface.co/{m["repo"]}/resolve/main/anatomy.png)

HTDemucs is really two networks. One looks at the song's spectrogram, the other listens to the raw waveform, and a
transformer compares notes between them. {m["short"]} makes these cuts:

- **No waveform half.** The whole second network is gone, along with the two transformer layers that compared the halves.
- **Less treble.** It stops at {m["band_khz"]:g} kHz instead of 22. Anything higher stays in the instrumental.
- **A lighter transformer.** Its time steps are {m["tpool"]}× coarser{", and its layers are half as wide inside" if m["ffn"] < 2048 else ""}.
{cuts}

What's left does {m["gmac"] / htd["gmac"]:.0%} of HTDemucs's math. {trained}
[Training code and details]({GITHUB}/tree/main/htd).
"""


def build_readme(m, htd, out_dir, models):
    repo, short, fam = m["repo"], m["short"], m["family"]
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
    neighbors = (" " + " and ".join(near) + ".") if near else ""
    if fam == "Voc_FT":
        nfft, frames, chunk, gain = 7680, 512, "523,264 samples (11.9 s)", "and multiply by 1.021"
        tfl_shape = f"Input and output `[1, {k}, 512, 4]`"
        ref = f"[`src/vocft_core.py`]({GITHUB}/blob/main/src/vocft_core.py) does all of this in PyTorch."
        made = how_made(m, full, htd)
        tags = "  - mdx-net\n"
    else:
        nfft, frames, chunk, gain = 4096, 336, "343,040 samples (7.8 s)", "(no gain)"
        tfl_shape = f"Input `[1, {k}, 336, 4]`, output `[1, 4, {k}, 336]`"
        ref = (f"[`src/htd_student.py`]({GITHUB}/blob/main/src/htd_student.py) has the model in PyTorch, with the STFT "
               "and iSTFT, and loads this repo's ONNX file.")
        made = how_made_htd(m, htd)
        tags = "  - htdemucs\n"
    return f"""---
license: mit
thumbnail: https://huggingface.co/{m['repo']}/resolve/main/og.png
pipeline_tag: audio-to-audio
tags:
  - audio-source-separation
  - vocal-separation
{tags}  - litert
  - onnx
  - webgpu
---

# {short}

{m["summary"]}

![{short} against HTDemucs and the other Dichroic models](https://huggingface.co/{repo}/resolve/main/frontier.png)

| | {short} | HTDemucs |
|---|---:|---:|
| Speed* | **{m["x_htd"]:.1f}×** | 1× |
| Vocal SDR | **{m["musdb30"]:.2f} dB** | {htd["musdb30"]:.2f} dB |
| A 3.5-minute song* | **{210 / m["composer_x_rt"]:.0f} seconds** | {210 / htd["composer_x_rt"]:.0f} seconds |

\\* On a Vega 8 iGPU with WebGPU. [How we measured]({GITHUB}/tree/main/bench).

Part of [Dichroic]({GITHUB}).{neighbors}

## Files

- `model.tflite` ({tfl_mb:.0f} MB): LiteRT, for LiteRT.js on WebGPU (`precision: "fp16"`) and for NPUs. {tfl_shape}.
- `model_fp16.onnx` ({onnx_mb:.0f} MB): fp16 weights with fp32 inputs and outputs, for ONNX Runtime, OpenVINO, DirectML or CoreML. Input and output `[1, 4, {k}, {frames}]`.
- `config.json`: the settings on this page, for code.

## Running it

Spectrogram of the mix in, spectrogram of the vocals out. Around that:

1. Take 44.1 kHz stereo audio in chunks of {chunk}. Don't overlap them.
2. STFT each channel: `n_fft = {nfft}`, `hop = 1024`, periodic Hann window, `center = True`. Keep the lowest {k} bins ({m["band_khz"]} kHz).
3. Stack as `[left real, left imag, right real, right imag]` and run the model.
4. Unstack the output the same way, zero-pad back to {nfft // 2 + 1:,} bins, and inverse STFT {gain}.

For the instrumental, subtract the vocals from the mix. {ref}

## How it was made

{made}"""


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

        vft = m["family"] == "Voc_FT"
        cfg = {
            "architecture": "mdx_tfc_tdf_unet" if vft else "htdemucs_frequency_branch",
            "family": m["family"],
            "base_model": "UVR-MDX-NET-Voc_FT" if vft else "htdemucs_ft (vocals), distilled from UVR-MDX-NET-Voc_FT",
            "repo_id": m["repo"],
            "sample_rate": 44100,
            "channels": 2,
            "n_fft": 7680 if vft else 4096,
            "hop_length": 1024,
            "dim_f": m["dim_f"],
            "dim_t": 512 if vft else 336,
            "chunk_samples": 1024 * (511 if vft else 335),
            "band_khz": m["band_khz"],
            "compensate": 1.021 if vft else 1.0,
            "recommended_overlap": 1.0,
            **({"layout": m["layout"]} if vft else {k: m[k] for k in ("tpool", "ffn", "dconv", "dec_dconv", "gn_fold")}),
            "metrics": {k: m[k] for k in ("musdb30", "cc30", "pub") if m.get(k) is not None},
            "webgpu": {"x_htdemucs": m["x_htd"], "x_realtime": m["x_rt"], "ms_per_chunk": m["ms_chunk"],
                       "composer_song_x_realtime": m["composer_x_rt"]},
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
