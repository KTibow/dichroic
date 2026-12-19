"""Gather every measurement behind the README into results/frontier.json: quality per model, and speed per device.

    python src/collect_results.py

Sources (all in this repo):
  quality   results/quality.jsonl (eval/evaluate.py), results/models.json (published Voc_FT scores)
  cpu       results/browser/composer_wasm.jsonl, song_wasm.jsonl, litert_wasm.jsonl
  igpu      results/browser/composer_webgpu.jsonl, song_webgpu.jsonl, litert_webgpu.jsonl, htd_engine.json
  t4        results/t4/colab_2026-12-19.json (results/t4/colab_prompt_v2.md)
  HTDemucs in LiteRT.js: results/webgpu_bench.json (2026-12-12)
Speeds are "× realtime": seconds of audio separated per second. "song" speeds are a whole song through Composer's host
code (what the README charts); "model" speeds are one chunk through the model alone.
"""
import json
import os
import statistics

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R = lambda *p: os.path.join(ROOT, "results", *p)

# Composer's names for the Dichroic models it ships
COMPOSER = {"dichroic-5x": "Voc_FT_5x", "dichroic-4x": "Voc_FT_4x", "dichroic-3x": "Voc_FT_3x", "dichroic-2x": "Voc_FT_2x",
            "voc-ft": "Voc_FT_litert", "fp16": "HTDemucs", "fp32": "HTDemucs"}
HTD_CHUNK_S = 335 * 1024 / 44100
# The HTD v2 models were trained and benchmarked under these names (results/htd_v2) and published under the others.
# The first series' HTD_11k_Fast was never published; it becomes HTD_11k_Fast_v1 so the v2 model can have the name.
PUBLISHED_AS = {"HTD_16k_Fast_GN": "HTD_16k", "HTD_11k_GN": "HTD_11k", "HTD_11k_Fast_GN": "HTD_11k_Fast",
                "HTD_8k_ASR_GN": "HTD_8k", "HTD_11k_Fast": "HTD_11k_Fast_v1"}
TRAINED_AS = {v: k for k, v in PUBLISHED_AS.items()}


def rename(d):
    """Apply PUBLISHED_AS to the model names in every per-model table of the output (everything before uses the
    training names)."""
    if not isinstance(d, dict):
        return d
    return {PUBLISHED_AS.get(k, k): rename(v) for k, v in d.items()}


def jsonl(path):
    if not os.path.exists(path):
        return []
    return [json.loads(l) for l in open(path) if l.startswith("{")]


def med(xs):
    return round(statistics.median(xs), 2) if xs else None


def quality():
    pub = json.load(open(R("models.json")))
    q = {"HTDemucs": {k: pub["htdemucs"][k] for k in ("musdb30", "cc30", "pub")}}
    for m in pub["models"]:
        q[TRAINED_AS.get(m["short"], m["short"])] = {k: m[k] for k in ("musdb30", "cc30", "pub") if m.get(k) is not None}
    for r in jsonl(R("quality.jsonl")):
        q.setdefault(r["name"], {}).update({k: r[k] for k in ("musdb30", "cc30", "pub") if k in r})
    return q


def composer(path):
    """Composer's own separation of a whole song: median xRT per model."""
    by = {}
    for r in jsonl(path):
        if "xRT" in r:
            by.setdefault(COMPOSER[r["variant"]], []).append(r["xRT"])
    return {k: med(v) for k, v in by.items()}


def litert(path):
    """LiteRT.js per-chunk timings: median over passes of each pass's median, as xRT. Drops runs with CPU fallback."""
    by = {}
    for r in jsonl(path):
        if "xRT" in r and not r.get("fallback") and not r.get("nonFinite"):
            by.setdefault(r["name"], []).append(r["xRT"])
    return {k: med(v) for k, v in by.items()}


def htd_engine(path):
    if not os.path.exists(path):
        return {}
    txt = open(path).read()
    rows = json.loads(txt[txt.index("["): txt.rindex("]") + 1])
    return {r["url"].split("/")[-2]: round(HTD_CHUNK_S * 1000 / r["msMedian"], 2) for r in rows if "msMedian" in r}


def t4():
    """Speeds from the 2026-12-19 Colab run, which timed every published model. Its HTD_11k_Fast is the first series'
    (HTD_11k_Fast_v1 after rename()). HTD_8k_d1_GN, a second-series d1 that only tied HTD_8k_d1, is left out, and so are the
    first-series models only the 2026-12-14 run timed (HTD_16k_Fast, HTD_11k_Compact, HTD_8k_Compact): none is charted."""
    d = json.load(open(R("t4", "colab_2026-12-19.json")))["models"]
    modes = {"eager_fp32": "eager_fp32", "eager_fp16": "eager_fp16", "compiled": "compiled_fp16", "ort_fp16": "ort_fp16_e2e"}
    x = lambda m, k: round(m["chunk_s"] * 1000 / m["modes"][k]["median_ms"], 1) if k in m["modes"] else None
    return {n: {out: x(m, k) for out, k in modes.items()} for n, m in d.items() if n != "HTD_8k_d1_GN"}


def main():
    out = {
        "quality": quality(),
        "cpu": {"composer": composer(R("browser", "composer_wasm.jsonl")), "song": litert(R("browser", "song_wasm.jsonl")),
                "model": litert(R("browser", "litert_wasm.jsonl"))},
        "igpu": {"composer": composer(R("browser", "composer_webgpu.jsonl")), "song": litert(R("browser", "song_webgpu.jsonl")),
                 "model": litert(R("browser", "litert_webgpu.jsonl")), "htd_engine_model": htd_engine(R("browser", "htd_engine.json"))},
        "t4": t4(),
    }
    # HTDemucs in LiteRT.js, one chunk through the model, measured 2026-12-12 on this machine (results/webgpu_bench.json)
    # in the same session as the six Voc_FT models. Its .tflite came from vocal-frontier's work folder, since deleted,
    # so it can't be rerun. The Voc_FT models ran in both sessions, so HTDemucs is carried over by their median
    # speed ratio between the two (today's / then).
    old = json.load(open(R("webgpu_bench.json")))
    then = {"Voc_FT_litert": "dich_Voc_FT_litert", "Voc_FT_2x": "dich_Voc_FT_2x", "Voc_FT_3x": "dich_Voc_FT_3x_h48",
            "Voc_FT_4x": "dich_Voc_FT_4x", "Voc_FT_4x_8k": "dich_Voc_FT_4x_8k", "Voc_FT_5x": "dich_Voc_FT_5x"}
    drift = statistics.median(out["igpu"]["model"][n] / old[k]["x_rt"] for n, k in then.items())
    out["igpu"]["model"]["HTDemucs"] = round(old["htd"]["x_rt"] * drift, 2)
    out["igpu"]["htdemucs_litert_note"] = {"measured_2026_12_12": old["htd"]["x_rt"], "session_drift": round(drift, 3)}
    out = rename(out)
    json.dump(out, open(R("frontier.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
