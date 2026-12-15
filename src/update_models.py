"""Refresh results/models.json (the catalog behind the README table and the Hugging Face cards) from
results/frontier.json (src/collect_results.py). Adds the HTDemucs family and puts every speed on the 2026-12-14 run.

    python src/update_models.py
"""
import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R = lambda *p: os.path.join(ROOT, "results", *p)

# What each HTDemucs-family model kept. tpool: the transformer's time steps are this many times coarser; ffn: its
# feed-forward width (HTDemucs: 2048); dconv: DConv layers per encoder level (HTDemucs: 2); gmac: src/count_macs.py.
HTD = {
    "HTD_16k_HQ": dict(dim_f=1536, band_khz=16.5, tpool=2, ffn=2048, dconv=2, gmac=45.8,
                       summary="Close to HTDemucs quality at over five times the speed.",
                       use="close to HTDemucs quality, much faster"),
    "HTD_11k_HQ": dict(dim_f=1024, band_khz=11.0, tpool=2, ffn=2048, dconv=2, gmac=29.9,
                       summary="Eight times HTDemucs's speed, and barely worse than HTD_16k_HQ.",
                       use="barely worse, another 1.5× faster"),
    "HTD_11k_Fast": dict(dim_f=1024, band_khz=11.0, tpool=4, ffn=1024, dconv=2, gmac=24.5,
                         summary="Nine times HTDemucs's speed: HTD_11k_HQ with a lighter transformer.",
                         use="a bit faster still"),
    "HTD_8k_Fast": dict(dim_f=768, band_khz=8.3, tpool=4, ffn=1024, dconv=2, gmac=18.3,
                        summary="Twelve times HTDemucs's speed, for transcribing a lot of music. Speech recognizers "
                                "ignore everything above 8 kHz, so this does too.",
                        use="transcribing huge libraries (8.3 kHz band)"),
    "HTD_8k_d1": dict(dim_f=768, band_khz=8.3, tpool=4, ffn=1024, dconv=1, gmac=17.9,
                      summary="The fastest Dichroic model: 14 times HTDemucs's speed, and over 1,000× realtime on a T4.",
                      use="as fast as it gets"),
}
HTDEMUCS_GMAC = 167.5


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
    h["gmac"] = HTDEMUCS_GMAC
    for name, spec in HTD.items():
        m = by.setdefault(name, {"repo": f"KTibow/{name}", "short": name, "dist": name, "run": f"htd/{name}"})
        m.pop("layout", None)
        m.pop("steps", None)
        m.update(family="HTDemucs", **spec)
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
