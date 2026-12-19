"""Score the 5 published HTD models (and optional unpublished S2 models) on musdb30 + win_a + win_b
in exact fp32 ORT CPU matching eval/evaluate.py, saving per-clip scores to results/htd_v2/published_scores.jsonl.

Reuses official musdb30 (w0) from results/quality.jsonl when present (verifying 50 clips) and scores win_a + win_b
one model and one clip at a time (<600 MB RSS).
"""
from __future__ import annotations

import gc
import json
import os
import resource
import sys
import time

import numpy as np
import soundfile as sf

ROOT = "/home/kendell/Code/dichroic"
sys.path.insert(0, ROOT)
from eval.evaluate import Separator, demix, sdr

OUTLIER_SONG = "PR_-_Happy_Daze"
PUBLISHED_HTD = ["HTD_16k_HQ", "HTD_11k_HQ", "HTD_11k_Fast", "HTD_8k_Fast", "HTD_8k_d1"]
OUT_JSONL = os.path.join(ROOT, "results", "htd_v2", "published_scores.jsonl")


def score_dir(sep: Separator, set_dir: str) -> dict[str, float]:
    per = {}
    for c in sorted(os.listdir(set_dir)):
        mp = os.path.join(set_dir, c, "mixture.flac")
        vp = os.path.join(set_dir, c, "vocals.flac")
        if not (os.path.exists(mp) and os.path.exists(vp)):
            continue
        x, _ = sf.read(mp, dtype="float32", always_2d=True)
        y, _ = sf.read(vp, dtype="float32", always_2d=True)
        est = demix(np.ascontiguousarray(x.T), sep.chunk, 1.0, sep)
        per[c] = round(float(sdr(y.T, est)), 4)
        del x, y, est
    return per


def mean_50_49(d: dict[str, float]) -> tuple[float, float]:
    m50 = round(float(np.mean(list(d.values()))), 4)
    m49 = round(float(np.mean([v for k, v in d.items() if k != OUTLIER_SONG])), 4)
    return m50, m49


def main():
    os.makedirs(os.path.dirname(OUT_JSONL), exist_ok=True)
    qual_map = {}
    with open(os.path.join(ROOT, "results", "quality.jsonl")) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                qual_map[r["name"]] = r

    done = set()
    if os.path.exists(OUT_JSONL):
        with open(OUT_JSONL) as f:
            for line in f:
                if line.strip():
                    done.add(json.loads(line)["name"])

    for name in PUBLISHED_HTD:
        if name in done:
            print(f"[PUB] {name} already scored", flush=True)
            continue
        t0 = time.time()
        model_path = os.path.join(ROOT, "htd", "results", "s2_runs", "runs", name, "core.onnx")
        assert os.path.exists(model_path), f"Missing {model_path}"
        sep = Separator(model_path, threads=4)

        if name in qual_map and len(qual_map[name].get("musdb30_clips", {})) == 50:
            w0_clips = {k: round(float(v), 4) for k, v in qual_map[name]["musdb30_clips"].items()}
        else:
            w0_clips = score_dir(sep, os.path.join(ROOT, "data", "sets", "musdb30"))

        wa_clips = score_dir(sep, os.path.join(ROOT, "data", "sets", "musdb30_win_a"))
        wb_clips = score_dir(sep, os.path.join(ROOT, "data", "sets", "musdb30_win_b"))
        del sep
        gc.collect()

        w0_50, w0_49 = mean_50_49(w0_clips)
        wa_50, wa_49 = mean_50_49(wa_clips)
        wb_50, wb_49 = mean_50_49(wb_clips)
        m3_50 = round((w0_50 + wa_50 + wb_50) / 3.0, 4)
        m3_49 = round((w0_49 + wa_49 + wb_49) / 3.0, 4)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        dt = time.time() - t0

        rec = {
            "name": name,
            "kind": "published_htd",
            "model_onnx": os.path.relpath(model_path, ROOT),
            "tflite": f"dist/{name}/model.tflite",
            "musdb30": w0_50,
            "musdb30_49": w0_49,
            "win_a_50": wa_50,
            "win_a_49": wa_49,
            "win_b_50": wb_50,
            "win_b_49": wb_49,
            "musdb30_3win_50": m3_50,
            "musdb30_3win_49": m3_49,
            "musdb30_clips": w0_clips,
            "win_a_clips": wa_clips,
            "win_b_clips": wb_clips,
            "sec": round(dt, 1),
        }
        with open(OUT_JSONL, "a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
        print(
            f"[PUB] {name:14s} w0={w0_50:.4f}(49:{w0_49:.4f}) 3win={m3_50:.4f}(49:{m3_49:.4f}) hd={w0_clips[OUTLIER_SONG]:+.2f} ({dt:.0f}s, RSS={rss:.0f} MB)",
            flush=True,
        )


if __name__ == "__main__":
    main()
