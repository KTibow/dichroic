"""Measure per-chunk latency of every ablation architecture on this machine (Ryzen 5 3501U / Vega 8):
  1. LiteRT.js WebGPU fp16  (bench/litert_bench.mjs, exported via src/htd_export.py)
  2. Custom WebGPU engine   (htd/bench/bench_gpu.mjs)
  3. ONNX Runtime CPU       (4 threads, fp32)

All architectures + control are timed in the same session, in shuffled order (3 passes),
keeping >= 1.8 GB RAM free at all times. Writes results/ablation/speeds.jsonl.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import shutil
import subprocess
import sys
import time

import numpy as np
import onnxruntime as ort

ROOT = "/home/kendell/Code/dichroic"
CHUNK_SEC = 335 * 1024 / 44100.0  # 7.7787s
CALIB_WAV = os.path.join(ROOT, "data/musdb/BKS_-_Bulldozer/mixture.flac")
CHECK_WAV = os.path.join(ROOT, "data/musdb/AM_Contra_-_Heart_Peripheral/mixture.flac")


def avail_mb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def load_1m() -> float:
    with open("/proc/loadavg") as f:
        return float(f.read().split()[0])


def wait_mem(min_mb: float = 2500.0, max_load: float | None = None, max_wait_s: int = 900):
    t0 = time.time()
    while True:
        mb = avail_mb()
        ld = load_1m()
        ok_mem = mb >= min_mb
        ok_ld = (max_load is None) or (ld <= max_load) or ((time.time() - t0) > max_wait_s)
        if ok_mem and ok_ld:
            return
        print(f"Waiting for host headroom: MemAvail={mb:.0f} MB (need {min_mb:.0f}), load1m={ld:.2f} (target <={max_load})...", flush=True)
        time.sleep(15)


def prepare_exports(arms: list[tuple[str, str]], work_dir: str, htd_models_dir: str, htd_refs_dir: str):
    """Export every arm in an isolated subprocess (so TF/onnx2tf RAM is 100% freed between models)."""
    os.makedirs(work_dir, exist_ok=True)
    os.makedirs(htd_models_dir, exist_ok=True)
    os.makedirs(htd_refs_dir, exist_ok=True)

    meta = {}
    for name, arm_dir in arms:
        out_dir = os.path.join(work_dir, name)
        tfl_path = os.path.join(out_dir, "model.tflite")
        onnx_exp = os.path.join(out_dir, "model.onnx")
        core_dst = os.path.join(htd_models_dir, f"{name}.onnx")
        ref_prefix = os.path.join(work_dir, "refs", name)
        os.makedirs(os.path.dirname(ref_prefix), exist_ok=True)

        cfg_dict = json.load(open(os.path.join(arm_dir, "cfg.json")))
        dim_f = cfg_dict["dim_f"]

        # 1. Copy core.onnx for custom WebGPU engine & ORT CPU
        core_src = os.path.join(arm_dir, "core.onnx")
        if not os.path.exists(core_dst):
            shutil.copy2(core_src, core_dst)

        # 2. Export LiteRT (.tflite + static fp32/fp16 ONNX) via src/htd_export.py --pt in isolated subprocess
        if not os.path.exists(tfl_path):
            wait_mem(2500.0)
            print(f"[EXPORT] {name} (dim_f={dim_f}) -> {out_dir} (MemAvail={avail_mb():.0f} MB)", flush=True)
            pt_path = os.path.join(arm_dir, "final_ema.pt")
            subprocess.run(
                [sys.executable, os.path.join(ROOT, "src", "htd_export.py"), pt_path, name, out_dir, "--pt", "--calib", CALIB_WAV, "--check", CHECK_WAV],
                cwd=ROOT, check=True,
            )
        else:
            print(f"[EXPORT] {name} already exported, reusing {tfl_path}", flush=True)

        # 3. Reference input/output on loudest chunk (matching bench/make_ref.py)
        if not (os.path.exists(ref_prefix + ".in.f32") and os.path.exists(ref_prefix + ".out.f32")):
            wait_mem(2200.0)
            subprocess.run(
                [sys.executable, os.path.join(ROOT, "bench", "make_ref.py"), onnx_exp, CHECK_WAV, ref_prefix],
                cwd=ROOT, check=True,
            )
        shutil.copy2(ref_prefix + ".in.f32", os.path.join(htd_refs_dir, f"{name}.in.f32"))
        shutil.copy2(ref_prefix + ".out.f32", os.path.join(htd_refs_dir, f"{name}.out.f32"))

        meta[name] = {
            "name": name,
            "dim_f": dim_f,
            "cfg": cfg_dict,
            "tflite": os.path.relpath(tfl_path, ROOT),
            "onnx_export": os.path.relpath(onnx_exp, ROOT),
            "core_onnx": core_dst,
            "core_url": "/" + os.path.relpath(core_dst, os.path.join(ROOT, "htd")),
            "ref_rel": os.path.relpath(ref_prefix, ROOT),
            "ref_in_url": "/" + os.path.relpath(os.path.join(htd_refs_dir, f"{name}.in.f32"), os.path.join(ROOT, "htd")),
            "ref_out_url": "/" + os.path.relpath(os.path.join(htd_refs_dir, f"{name}.out.f32"), os.path.join(ROOT, "htd")),
        }
    return meta


def bench_litert(meta: dict, passes: int, work_dir: str) -> list[dict]:
    wait_mem(2600.0, max_load=3.5)
    jobs = [
        {
            "name": name,
            "tflite": m["tflite"],
            "ref": m["ref_rel"],
            "dims": [1, 4, m["dim_f"], 336],
            "accel": "webgpu",
            "warm": 2,
            "reps": 5,
        }
        for name, m in meta.items()
    ]
    jf = os.path.join(work_dir, "litert_jobs.json")
    json.dump(jobs, open(jf, "w"), indent=2)
    print(f"\n=== Timing LiteRT.js WebGPU fp16 ({len(jobs)} models x {passes} shuffled passes) ===", flush=True)
    proc = subprocess.run(
        ["node", os.path.join(ROOT, "bench", "litert_bench.mjs"), jf, f"--passes={passes}"],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    raw = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            rec = json.loads(line)
            raw.append(rec)
            print("  [LiteRT]", line, flush=True)
    return raw


def bench_custom_engine(meta: dict, passes: int, work_dir: str, seed: int = 123) -> list[dict]:
    rng = random.Random(seed)
    names = list(meta.keys())
    raw = []
    print(f"\n=== Timing Custom WebGPU Engine ({len(names)} models x {passes} shuffled passes) ===", flush=True)
    for p in range(passes):
        wait_mem(2500.0, max_load=3.5)
        order = names[:]
        rng.shuffle(order)
        # Warmup GPU clock with first model once, then time shuffled order
        jobs = [
            {
                "url": meta[order[0]]["core_url"],
                "warm": 2,
                "reps": 1,
                "profile": False,
                "f16": True,
                "halfConv": True,
                "halfGemm": False,
            }
        ]
        for n in order:
            m = meta[n]
            jobs.append({
                "url": m["core_url"],
                "refIn": m["ref_in_url"],
                "refOut": m["ref_out_url"],
                "warm": 2,
                "reps": 5,
                "profile": False,
                "f16": True,
                "halfConv": True,
                "halfGemm": False,
            })
        jf = os.path.join(work_dir, f"custom_p{p}.json")
        json.dump(jobs, open(jf, "w"), indent=2)
        proc = subprocess.run(
            ["node", os.path.join(ROOT, "htd", "bench", "bench_gpu.mjs"), jf],
            cwd=ROOT, capture_output=True, text=True, check=True,
        )
        out = json.loads(proc.stdout)
        for n, res in zip(order, out[1:]):
            rec = {
                "name": n,
                "pass": p,
                "engine": "custom_webgpu_fp16",
                **res,
            }
            if "msMedian" in res:
                rec["xRT"] = round(CHUNK_SEC / (res["msMedian"] / 1000.0), 2)
            raw.append(rec)
            print(f"  [Custom p{p}] {n:22s} msMedian={res.get('msMedian')} snr={res.get('snr')} err={res.get('error')}", flush=True)
    return raw


def bench_ort_cpu(meta: dict, passes: int, threads: int = 4, seed: int = 456) -> list[dict]:
    rng = random.Random(seed)
    names = list(meta.keys())
    raw = []
    print(f"\n=== Timing ONNX Runtime CPU ({threads} threads, {len(names)} models x {passes} shuffled passes) ===", flush=True)
    for p in range(passes):
        wait_mem(2500.0, max_load=3.5)
        order = names[:]
        rng.shuffle(order)
        for n in order:
            wait_mem(2200.0)
            m = meta[n]
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(m["core_onnx"], sess_options=opts, providers=["CPUExecutionProvider"])
            inp_name = sess.get_inputs()[0].name
            inp = np.fromfile(os.path.join(ROOT, m["ref_rel"] + ".in.f32"), dtype=np.float32).reshape(1, 4, m["dim_f"], 336)
            sess.run(None, {inp_name: inp})  # 1 warmup
            ts = []
            for _ in range(3):
                t0 = time.perf_counter()
                sess.run(None, {inp_name: inp})
                ts.append((time.perf_counter() - t0) * 1000.0)
            del sess
            gc.collect()
            ts.sort()
            med = round(ts[len(ts) // 2], 1)
            rec = {
                "name": n,
                "pass": p,
                "engine": f"ort_cpu_{threads}t",
                "msMedian": med,
                "ms": [round(x, 1) for x in ts],
                "xRT": round(CHUNK_SEC / (med / 1000.0), 2),
            }
            raw.append(rec)
            print(f"  [ORT-CPU p{p}] {n:22s} msMedian={med:7.1f} ms ({rec['xRT']:5.2f}x)", flush=True)
    return raw


def summarize(raw_by_engine: dict[str, list[dict]], meta: dict, ctrl_name: str, out_jsonl: str):
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    rows = []
    for engine, recs in raw_by_engine.items():
        by_name: dict[str, list[dict]] = {}
        for r in recs:
            by_name.setdefault(r["name"], []).append(r)

        # Compute per-model median across passes
        meds = {}
        for n, rs in by_name.items():
            ok = [r["msMedian"] for r in rs if "msMedian" in r and not r.get("error")]
            meds[n] = round(float(np.median(ok)), 2) if ok else None

        ctrl_ms = meds.get(ctrl_name)
        for n, rs in sorted(by_name.items()):
            ok_ms = [r["msMedian"] for r in rs if "msMedian" in r and not r.get("error")]
            errs = [r["error"] for r in rs if r.get("error")]
            fallbacks = [r["fallback"] for r in rs if r.get("fallback")]
            snrs = []
            for r in rs:
                if isinstance(r.get("snr"), dict) and "snr" in r["snr"]:
                    snrs.append(r["snr"]["snr"])
                elif isinstance(r.get("snr"), (int, float)):
                    snrs.append(r["snr"])
            med = meds[n]
            row = {
                "timestamp": ts,
                "name": n,
                "engine": engine,
                "dim_f": meta[n]["dim_f"],
                "cfg": meta[n]["cfg"],
                "ms_median": med,
                "ms_passes": ok_ms,
                "x_rt": round(CHUNK_SEC / (med / 1000.0), 2) if med else None,
                "ctrl_name": ctrl_name,
                "ctrl_ms": ctrl_ms,
                "ms_saved_vs_ctrl": round(ctrl_ms - med, 2) if (med is not None and ctrl_ms is not None) else None,
                "pct_saved_vs_ctrl": round((ctrl_ms - med) / ctrl_ms * 100.0, 2) if (med is not None and ctrl_ms) else None,
                "snr_vs_fp32": round(float(np.median(snrs)), 2) if snrs else None,
                "fallback": fallbacks[0] if fallbacks else None,
                "errors": errs if errs else None,
            }
            rows.append(row)

    with open(out_jsonl, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"\nWrote {len(rows)} speed records to {out_jsonl}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms_json", required=True, help="JSON list of [name, arm_dir] pairs (must include control)")
    ap.add_argument("--ctrl", required=True, help="Control arm name in arms_json")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/ablation/speeds.jsonl"))
    a = ap.parse_args()

    arms = json.load(open(a.arms_json))
    work_dir = os.path.join(ROOT, "results/ablation/_bench_work")
    htd_models_dir = os.path.join(ROOT, "htd/models/ablation")
    htd_refs_dir = os.path.join(ROOT, "htd/bench/refs_ablation")

    meta = prepare_exports(arms, work_dir, htd_models_dir, htd_refs_dir)
    litert_raw = bench_litert(meta, a.passes, work_dir)
    custom_raw = bench_custom_engine(meta, a.passes, work_dir)
    cpu_raw = bench_ort_cpu(meta, a.passes, threads=4)

    # Save raw pass data too
    json.dump(
        {"litert_webgpu_fp16": litert_raw, "custom_webgpu_fp16": custom_raw, "ort_cpu_4t": cpu_raw},
        open(os.path.join(work_dir, "raw_passes.json"), "w"),
        indent=2,
    )
    summarize(
        {"litert_webgpu_fp16": litert_raw, "custom_webgpu_fp16": custom_raw, "ort_cpu_4t": cpu_raw},
        meta,
        a.ctrl,
        a.out,
    )


if __name__ == "__main__":
    main()
