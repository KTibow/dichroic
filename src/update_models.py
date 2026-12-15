"""Refresh results/models.json (the catalog behind the README table and the Hugging Face cards) from
results/frontier.json (src/collect_results.py). Adds the HTDemucs family and puts every speed on the 2026-12-14 run.

    python src/update_models.py
"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R = lambda *p: os.path.join(ROOT, "results", *p)

HTD = {  # name: (dim_f, band kHz, layout, summary, use)
    "HTD_16k_HQ": (1536, 16.5, "16.5 kHz band, channels 48/96/192/384, 2-layer DConv in the encoder, 3 transformer layers "
                   "at 2× time pooling, feed-forward 2048",
                   "The cleanest of the HTDemucs family: HTDemucs's frequency branch at a 16.5 kHz band, retrained "
                   "toward Voc_FT.", "The cleanest of the HTDemucs family; full 16.5 kHz band."),
    "HTD_11k_HQ": (1024, 11.0, "11.0 kHz band, channels 48/96/192/384, 2-layer DConv in the encoder, 3 transformer layers "
                   "at 2× time pooling, feed-forward 2048",
                   "HTDemucs's frequency branch at an 11 kHz band, retrained toward Voc_FT.",
                   "0.15 dB under HTD_16k_HQ at 1.5× its speed."),
    "HTD_11k_Fast": (1024, 11.0, "11.0 kHz band, channels 48/96/192/384, 2-layer DConv in the encoder, 3 transformer "
                     "layers at 4× time pooling, feed-forward 1024",
                     "HTD_11k_HQ with a lighter transformer.", "A lighter transformer than HTD_11k_HQ."),
    "HTD_8k_Fast": (768, 8.3, "8.3 kHz band, channels 48/96/192/384, 2-layer DConv in the encoder, 3 transformer layers "
                    "at 4× time pooling, feed-forward 1024",
                    "HTDemucs's frequency branch at an 8.3 kHz band, for speech recognition and lyric alignment.",
                    "Lyric alignment and speech recognition, fast (8.3 kHz band)."),
    "HTD_8k_d1": (768, 8.3, "8.3 kHz band, channels 48/96/192/384, 1-layer DConv in the encoder, 3 transformer layers "
                  "at 4× time pooling, feed-forward 1024",
                  "The fastest Dichroic model: HTDemucs's frequency branch at an 8.3 kHz band with one DConv layer per "
                  "level.", "The fastest."),
}


def main():
    f = json.load(open(R("frontier.json")))
    cat = json.load(open(R("models.json")))
    lineup = json.load(open(R("lineup.json")))
    g, cpu, q = f["igpu"], f["cpu"], f["quality"]
    hx = g["model"]["HTDemucs"]
    cat["_about"] = (
        "Published Dichroic models and the HTDemucs reference. x_rt: × realtime, one chunk through the model, LiteRT.js "
        "WebGPU fp16 on a Radeon Vega 8 iGPU (Ryzen 5 3501U), median of 3 shuffled passes, 2026-12-14 "
        "(results/browser/litert_webgpu.jsonl). x_htd: x_rt / HTDemucs's x_rt in LiteRT.js on the same machine "
        f"({g['htdemucs_litert_note']['measured_2026_12_12']}× on 2026-12-12, carried to this run by the Voc_FT models' "
        f"median session drift, {g['htdemucs_litert_note']['session_drift']}). composer_x_rt: × realtime for a whole "
        "3.5 min song through Better Lyrics Composer's pipeline (results/browser/song_webgpu.jsonl). cpu_x_rt: the same on "
        "the CPU, LiteRT.js 1-thread WASM, 60 s song. Quality: global vocal SDR at no overlap; musdb30 = 50 MUSDB18-HQ "
        "test excerpts, cc30 = 50 ccMixter a cappellas over MUSDB18-HQ accompaniments, pub = their mean (eval/). gmac: "
        "billions of multiply-adds per chunk, counted from the ONNX graph.")
    h = cat["htdemucs"]
    h.update(x_htd=1.0, x_rt=hx, composer_x_rt=g["composer"]["HTDemucs"], cpu_x_rt=cpu["composer"]["HTDemucs"],
             composer_note="ONNX Runtime Web, fp16 on WebGPU / fp32 on the CPU, 25% overlap, as Composer runs it")
    for m in cat["models"]:
        m.setdefault("family", "Voc_FT")
    by = {m["short"]: m for m in cat["models"]}
    for name, (k, band, layout, summary, use) in HTD.items():
        by.setdefault(name, {"repo": f"KTibow/{name}", "short": name, "dist": name, "run": f"htd/{name}", "family": "HTDemucs"})
        by[name].update(family="HTDemucs", dim_f=k, band_khz=band, layout=layout, summary=summary, use=use, steps=None)
    for name, m in by.items():
        m["musdb30"] = q[name]["musdb30"]
        x = g["model"][name]
        m.update(x_rt=x, x_htd=round(x / hx, 2), ms_chunk=round((511 if m["family"] == "Voc_FT" else 335) * 1024 / 44100 / x * 1000, 1),
                 composer_x_rt=g["song"].get(name), cpu_x_rt=cpu["song"].get(name) or cpu["composer"].get(name))
        if m["family"] == "HTDemucs":
            m["engine_x_rt"] = g["htd_engine_model"].get(name)
    order = lineup["Voc_FT"] + lineup["HTDemucs"]
    cat["models"] = sorted(by.values(), key=lambda m: order.index(m["short"]))
    json.dump(cat, open(R("models.json"), "w"), indent=1, ensure_ascii=False)
    for m in cat["models"]:
        print(f"{m['short']:14s} {m['x_htd']:5.2f}× {m['musdb30']:6.2f} dB  composer {m['composer_x_rt']}  cpu {m['cpu_x_rt']}")


if __name__ == "__main__":
    main()
