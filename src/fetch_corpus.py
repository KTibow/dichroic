"""Streaming parallel fetcher for raw stereo audio excerpts from a Hugging Face storage bucket.

Each song yields up to 2 x 16 s stereo 44.1 kHz windows (at 35% and 65% of song duration),
stored as int16 memmaps `<out>/shard_<k>.npy` (and periodically flushed to `<out>/part_<k>.npy`
so training can begin within ~60 s while the rest of the corpus downloads in the background).

Usage:
    python src/fetch_corpus.py --bucket KTibow/lyric-asr-audio --out /data/corpus --songs 4800 --workers 24
"""
import argparse
import json
import os
import random
import subprocess
import sys
import time

import numpy as np

SR = 44100
L = 705600  # 16.0 s at 44.1 kHz


def decode(path: str, dur: float) -> list[np.ndarray]:
    outs = []
    for frac in (0.35, 0.65):
        ss = max(0.0, dur * frac - L / SR / 2)
        try:
            raw = subprocess.run(
                [
                    "ffmpeg", "-v", "error", "-nostdin",
                    "-ss", f"{ss:.2f}", "-t", f"{L / SR + 0.5:.2f}",
                    "-i", path, "-f", "f32le", "-ac", "2", "-ar", str(SR), "-",
                ],
                capture_output=True,
                check=True,
                timeout=60,
            ).stdout
        except Exception:
            continue
        x = np.frombuffer(raw, np.float32).reshape(-1, 2).T
        if x.shape[1] < L:
            continue
        x = x[:, :L]
        if np.sqrt(np.mean(x ** 2)) < 0.02:
            continue
        outs.append(np.clip(np.round(x * 32767), -32768, 32767).astype(np.int16))
    return outs


def flush_part(out_dir: str, k: int, mm: np.memmap, n: int):
    if n < 4:
        return
    mm.flush()
    tmp_p = f"{out_dir}/part_{k}.writing.npy"
    dst_p = f"{out_dir}/part_{k}.npy"
    np.save(tmp_p, np.ascontiguousarray(mm[:n]))
    os.replace(tmp_p, dst_p)


def worker(a, k: int, items: list[tuple[str, str]]):
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    tmp = os.path.join(a.tmp_dir, f"fetch_tmp_{k}")
    os.makedirs(tmp, exist_ok=True)
    cap = len(items) * 2
    tmp_mm = f"{a.out}/shard_{k}.tmp.npy"
    mm = np.lib.format.open_memmap(tmp_mm, mode="w+", dtype=np.int16, shape=(cap, 2, L))
    n, ids = 0, []
    last_flush = 0
    for b0 in range(0, len(items), 16):
        batch = items[b0 : b0 + 16]
        pairs = [(p, f"{tmp}/{sid}{os.path.splitext(p)[1]}") for sid, p in batch]
        for attempt in range(3):
            try:
                api.download_bucket_files(a.bucket, pairs)
                break
            except Exception as e:
                print(f"[w{k}] download retry {attempt}: {e}", flush=True)
                time.sleep(3)
        for (sid, _), (_, lp) in zip(batch, pairs):
            try:
                if not os.path.exists(lp):
                    continue
                dur = float(
                    subprocess.run(
                        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", lp],
                        capture_output=True,
                        text=True,
                        timeout=20,
                    ).stdout.strip()
                    or 0
                )
                if dur >= 45:
                    for w in decode(lp, dur):
                        mm[n] = w
                        n += 1
                        ids.append(sid)
            finally:
                if os.path.exists(lp):
                    os.remove(lp)
        # Flush a streaming part file early so training starts within ~60s
        if n - last_flush >= 32 or (last_flush == 0 and n >= 8):
            flush_part(a.out, k, mm, n)
            last_flush = n
        if k == 0:
            print(f"[w0] {b0 + len(batch)}/{len(items)} songs -> {n} excerpts", flush=True)
    mm.flush()
    del mm
    old = np.load(tmp_mm, mmap_mode="r")
    final_p = f"{a.out}/shard_{k}.npy"
    np.save(final_p, np.ascontiguousarray(old[:n]))
    del old
    os.remove(tmp_mm)
    part_p = f"{a.out}/part_{k}.npy"
    if os.path.exists(part_p):
        os.remove(part_p)
    json.dump(ids, open(f"{a.out}/shard_{k}.json", "w"))
    print(f"[w{k}] DONE {n} excerpts", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bucket", default="KTibow/lyric-asr-audio")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tmp_dir", default="/tmp/dichroic_fetch")
    ap.add_argument("--songs", type=int, default=4800)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--worker", type=int, default=-1)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plist = f"{a.out}/pool.json"
    if a.worker >= 0:
        pool = json.load(open(plist))
        worker(a, a.worker, pool[a.worker :: a.workers])
        return

    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    t0 = time.time()
    by_id = {}
    for it in api.list_bucket_tree(a.bucket, prefix="audio", recursive=False):
        p = it.path
        if p.endswith((".webm", ".m4a")):
            sid = os.path.splitext(os.path.basename(p))[0]
            if sid not in by_id or p.endswith(".webm"):
                by_id[sid] = p
    pool = sorted(by_id.items())
    random.Random(a.seed).shuffle(pool)
    print(f"bucket has {len(pool)} songs; taking {a.songs} ({time.time() - t0:.0f}s)", flush=True)
    json.dump(pool[: a.songs], open(plist, "w"))
    procs = [
        subprocess.Popen(
            [
                sys.executable, __file__,
                "--out", a.out,
                "--tmp_dir", a.tmp_dir,
                "--songs", str(a.songs),
                "--workers", str(a.workers),
                "--worker", str(k),
                "--bucket", a.bucket,
            ]
        )
        for k in range(a.workers)
    ]
    for p in procs:
        p.wait()
    print(f"FETCH DONE in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
