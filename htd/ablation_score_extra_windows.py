"""Score all 24 saved ablation models on the two prespecified extra 30s windows (win_a, win_b) per MUSDB18-HQ track.

One model at a time, one clip at a time (streams 30s slices via soundfile start/frames -> <500 MB RSS).
Resumable: appends one JSON line per completed model to results/ablation/extra_windows_scores.jsonl.
Matches eval/evaluate.py exact fp32 ONNX Runtime CPU chunking (no overlap).
"""
from __future__ import annotations

import argparse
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

SR = 44100
WIN_FRAMES = 30 * SR
TSV_IN = os.path.join(ROOT, "results", "ablation", "musdb30_extra_windows.tsv")
RUNS_IN = os.path.join(ROOT, "results", "ablation", "runs.jsonl")
OUT_JSONL = os.path.join(ROOT, "results", "ablation", "extra_windows_scores.jsonl")


def load_manifest(path: str) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            p = line.strip().split("\t")
            rows.append({
                "track": p[0],
                "dur_s": int(p[1]),
                "s0": int(p[2]),
                "sa": int(p[5]),
                "vmra": float(p[8]),
                "sb": int(p[9]),
                "vmrb": float(p[12]),
            })
    return rows


def score_slice(sep: Separator, track: str, start_s: int) -> float:
    mp = os.path.join(ROOT, "data", "musdb", track, "mixture.flac")
    vp = os.path.join(ROOT, "data", "musdb", track, "vocals.flac")
    x, _ = sf.read(mp, start=start_s * SR, frames=WIN_FRAMES, dtype="float32", always_2d=True)
    y, _ = sf.read(vp, start=start_s * SR, frames=WIN_FRAMES, dtype="float32", always_2d=True)
    est = demix(np.ascontiguousarray(x.T), sep.chunk, 1.0, sep)
    val = float(sdr(y.T, est))
    del x, y, est
    return round(val, 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=OUT_JSONL)
    a = ap.parse_args()

    manifest = load_manifest(TSV_IN)
    assert len(manifest) == 50, f"Expected 50 tracks, got {len(manifest)}"
    runs = [json.loads(l) for l in open(RUNS_IN) if l.strip()]

    done = set()
    if os.path.exists(a.out):
        with open(a.out) as f:
            for line in f:
                if line.strip():
                    done.add(json.loads(line)["name"])

    print(f"Scoring {len(runs)} models ({len(done)} already done) on 50x2=100 extra windows (threads={a.threads})", flush=True)
    t_all = time.time()

    for idx, r in enumerate(runs):
        name = r["name"]
        if name in done:
            continue
        t0 = time.time()
        model_path = os.path.join(ROOT, r["core_onnx"])
        sep = Separator(model_path, threads=a.threads)

        win_a, win_b = {}, {}
        for row in manifest:
            tr = row["track"]
            win_a[tr] = score_slice(sep, tr, row["sa"])
            win_b[tr] = score_slice(sep, tr, row["sb"])

        del sep
        gc.collect()

        mean_a = round(float(np.mean(list(win_a.values()))), 4)
        mean_b = round(float(np.mean(list(win_b.values()))), 4)
        # Also compute 3-window mean (official s0 + win_a + win_b)
        mean_0 = float(r["musdb30"])
        mean_3 = round((mean_0 + mean_a + mean_b) / 3.0, 4)
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        dt = time.time() - t0

        rec = {
            "round": r["round"],
            "name": name,
            "arm_key": r["arm_key"],
            "seed": r["seed"],
            "step": r["step"],
            "musdb30_w0": round(mean_0, 4),
            "musdb30_wa": mean_a,
            "musdb30_wb": mean_b,
            "musdb30_3win": mean_3,
            "win_a_clips": win_a,
            "win_b_clips": win_b,
            "sec": round(dt, 1),
        }
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
            f.flush()
        done.add(name)
        print(
            f"[{len(done):2d}/{len(runs)}] {name:22s} | w0={mean_0:.4f} wa={mean_a:.4f} wb={mean_b:.4f} -> 3win={mean_3:.4f} | {dt:5.1f}s (peak RSS={rss:.0f} MB)",
            flush=True,
        )

    print(f"ALL {len(done)}/{len(runs)} MODELS SCORED in {(time.time() - t_all)/60:.1f} min!", flush=True)


if __name__ == "__main__":
    main()
