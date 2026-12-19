"""Write the job files bench/run_browser.sh runs (data/bench/*.json), and each model's reference input/output.

    python bench/make_jobs.py --song song.wav --short song60.wav --ref loud_song.flac

--song / --short: the songs for whole-song timing on WebGPU / on the CPU (Composer's runs use a 3.5 min and a 60 s song).
--ref: a loud song; each model's reference is its loudest chunk (bench/make_ref.py), where fp16 trouble shows up.
Models come from dist/ (the published exports).
"""
import argparse
import json
import os
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VOC_FT = {"Voc_FT_litert": ("Voc_FT_litert", 3072), "Voc_FT_2x": ("Voc_FT_2x", 2048), "Voc_FT_3x": ("Voc_FT_3x_h48", 2048),
          "Voc_FT_4x": ("Voc_FT_4x", 2048), "Voc_FT_4x_8k": ("Voc_FT_4x_8k", 1536), "Voc_FT_5x": ("Voc_FT_5x", 1536)}
HTD = {"HTD_16k_HQ": 1536, "HTD_16k_Fast": 1536, "HTD_11k_HQ": 1024, "HTD_11k_Fast": 1024, "HTD_11k_Compact": 1024,
       "HTD_8k_Fast": 768, "HTD_8k_d1": 768, "HTD_8k_Compact": 768,
       # v2 (results/htd_v2): decoder DConvs back, GroupNorm folded on the high-res levels (_GN) or all of them (_gn_all)
       "HTD_16k_Full": 1536, "HTD_16k_GN": 1536, "HTD_16k_Fast_GN": 1536, "HTD_11k_Full": 1024, "HTD_11k_GN": 1024,
       "HTD_11k_Fast_GN": 1024, "HTD_11k_Fast_gn_all": 1024, "HTD_8k_ASR_GN": 768, "HTD_8k_ASR_gn_all": 768}
V2 = ("HTD_16k_Full", "HTD_16k_GN", "HTD_16k_Fast_GN", "HTD_11k_Full", "HTD_11k_GN", "HTD_11k_Fast_GN", "HTD_11k_Fast_gn_all",
      "HTD_8k_ASR_GN", "HTD_8k_ASR_gn_all")
# On the CPU, Composer itself times Voc_FT_5x, Voc_FT_3x and Voc_FT_litert (composer_wasm.jsonl); these are the rest.
CPU = ("HTD_16k_HQ", "HTD_11k_HQ", "HTD_11k_Fast", "HTD_8k_Fast", "HTD_8k_d1", "HTD_8k_Compact",
       "Voc_FT_4x_8k", "Voc_FT_4x", "Voc_FT_2x") + V2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--song", required=True)
    ap.add_argument("--short", required=True)
    ap.add_argument("--ref", required=True)
    a = ap.parse_args()
    out = os.path.join(ROOT, "data", "bench")
    os.makedirs(out, exist_ok=True)
    jobs = [dict(name=n, tflite=f"dist/{n}/model.tflite", ref=f"data/bench/{n}", dims=[1, 4, k, 336]) for n, k in HTD.items()]
    jobs += [dict(name=n, tflite=f"dist/{d}/model.tflite", ref=f"data/bench/{d}", dims=[1, 4, k, 512]) for n, (d, k) in VOC_FT.items()]
    for j in jobs:
        d = os.path.basename(j["ref"])
        subprocess.run([sys.executable, os.path.join(ROOT, "bench", "make_ref.py"), f"dist/{d}/model.onnx", a.ref, j["ref"]],
                       cwd=ROOT, check=True)
    w = lambda name, js: json.dump(js, open(os.path.join(out, name), "w"), indent=0)
    w("litert_webgpu.json", [dict(j, accel="webgpu", warm=2, reps=5) for j in jobs])
    per_chunk_cpu = ("HTD_16k_HQ", "HTD_11k_HQ", "HTD_11k_Fast", "HTD_8k_Fast", "HTD_8k_d1", "Voc_FT_5x", "Voc_FT_3x", "Voc_FT_litert") + V2
    w("litert_wasm.json", [dict(j, accel="wasm", threads=1, warm=1, reps=2) for j in jobs if j["name"] in per_chunk_cpu])
    w("song_webgpu.json", [dict(j, accel="webgpu", song=os.path.abspath(a.song), passes=1) for j in jobs])
    w("song_wasm.json", [dict(j, accel="wasm", threads=1, song=os.path.abspath(a.short), passes=1) for j in jobs if j["name"] in CPU])
    # htd/engine reads the training exports (htd/results/s2_runs/runs/<name>/core.onnx), served from htd/
    refs = os.path.join(ROOT, "htd", "bench", "refs")
    os.makedirs(refs, exist_ok=True)
    for n in HTD:
        for s in (".in.f32", ".out.f32"):
            with open(os.path.join(out, n + s), "rb") as src, open(os.path.join(refs, n + s), "wb") as dst:
                dst.write(src.read())
    w("htd_engine.json", [dict(url=f"/results/s2_runs/runs/{n}/core.onnx", refIn=f"/bench/refs/{n}.in.f32",
                               refOut=f"/bench/refs/{n}.out.f32", warm=2, reps=5, profile=False, f16=True, halfConv=True,
                               halfGemm=False) for n in HTD])
    print("wrote", sorted(os.listdir(out)))


if __name__ == "__main__":
    main()
