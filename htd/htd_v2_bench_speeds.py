"""Interleaved-control Vega 8 speed benchmark for HTD v2 + published HTD models.

Measures EVERY model in the exact same 3-pass interleaved-control session (`ctrl -> cand -> ctrl`)
on BOTH WebGPU engines:
  1. LiteRT.js WebGPU fp16 (`bench/litert_bench.mjs`, using deployment `model.tflite`)
  2. Custom WebGPU engine fp16 (`htd/bench/bench_gpu.mjs`, using training `core.onnx`)

Saves per-engine normalized & raw latency records to results/htd_v2/speeds.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time

import numpy as np

ROOT = "/home/kendell/Code/dichroic"
OUT_DIR = os.path.join(ROOT, "results", "htd_v2")
WORK_DIR = os.path.join(OUT_DIR, "_speed_work")
HTD_SERVE = os.path.join(ROOT, "htd", "models", "htd_v2")
CHECK_WAV = os.path.join(ROOT, "data/musdb/AM_Contra_-_Heart_Peripheral/mixture.flac")
CHUNK_SEC = 335 * 1024 / 44100.0

PUBLISHED_HTD = [
    ("HTD_16k_HQ",   1536),
    ("HTD_11k_HQ",   1024),
    ("HTD_11k_Fast", 1024),
    ("HTD_8k_Fast",   768),
    ("HTD_8k_d1",     768),
]


def avail_mb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def load_1m() -> float:
    with open("/proc/loadavg") as f:
        return float(f.read().split()[0])


def wait_mem(min_mb: float = 2200.0, max_load: float | None = 4.0, max_wait_s: int = 300):
    t0 = time.time()
    while True:
        mb, ld = avail_mb(), load_1m()
        ok_m = mb >= min_mb
        ok_l = (max_load is None) or (ld <= max_load) or ((time.time() - t0) > max_wait_s)
        if ok_m and ok_l:
            return
        print(f"[WAIT] MemAvail={mb:.0f} MB, load1m={ld:.2f}...", flush=True)
        time.sleep(15)


def ensure_symlink(src: str, dst: str):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.islink(dst) or os.path.exists(dst):
        os.remove(dst)
    os.symlink(os.path.abspath(src), dst)


def build_manifest(v2_entries: list[tuple[str, str, int]]) -> dict[str, dict]:
    """v2_entries: list of (name, run_dir_with_core_onnx, dim_f).
    Control bracket is HTD_11k_Full (exact same shape as ablation ctrl: 1024, full live-GN, tp2, FFN 4x).
    """
    os.makedirs(WORK_DIR, exist_ok=True)
    os.makedirs(HTD_SERVE, exist_ok=True)
    meta = {}

    # 1. New v2 models (must already be exported to results/htd_v2/exports/<name>/)
    for name, run_dir, dim_f in v2_entries:
        exp_dir = os.path.join(OUT_DIR, "exports", name)
        tfl = os.path.join(exp_dir, "model.tflite")
        ref = os.path.join(exp_dir, "ref")
        core = os.path.join(run_dir, "core.onnx")
        assert os.path.exists(tfl), f"Missing {tfl}"
        assert os.path.exists(ref + ".in.f32"), f"Missing {ref}.in.f32"
        assert os.path.exists(core), f"Missing {core}"
        link = os.path.join(HTD_SERVE, f"{name}.onnx")
        ensure_symlink(core, link)
        meta[name] = {
            "name": name,
            "kind": "htd_v2",
            "dim_f": dim_f,
            "tflite": os.path.relpath(tfl, ROOT),
            "ref_rel": os.path.relpath(ref, ROOT),
            "core_url": "/" + os.path.relpath(link, os.path.join(ROOT, "htd")),
        }

    # 2. Published HTD models
    pub_refs = os.path.join(WORK_DIR, "pub_refs")
    os.makedirs(pub_refs, exist_ok=True)
    for name, dim_f in PUBLISHED_HTD:
        tfl = os.path.join(ROOT, "dist", name, "model.tflite")
        onnx_dep = os.path.join(ROOT, "dist", name, "model.onnx")
        core = os.path.join(ROOT, "htd", "results", "s2_runs", "runs", name, "core.onnx")
        ref = os.path.join(pub_refs, name)
        assert os.path.exists(tfl) and os.path.exists(core), f"Missing published files for {name}"
        if not (os.path.exists(ref + ".in.f32") and os.path.exists(ref + ".out.f32")):
            print(f"[REF] Generating ref for published {name}...", flush=True)
            subprocess.run([sys.executable, os.path.join(ROOT, "bench", "make_ref.py"), onnx_dep, CHECK_WAV, ref], cwd=ROOT, check=True)
        link = os.path.join(HTD_SERVE, f"pub_{name}.onnx")
        ensure_symlink(core, link)
        meta[name] = {
            "name": name,
            "kind": "published_htd",
            "dim_f": dim_f,
            "tflite": os.path.relpath(tfl, ROOT),
            "ref_rel": os.path.relpath(ref, ROOT),
            "core_url": "/" + os.path.relpath(link, os.path.join(ROOT, "htd")),
        }

    return meta


def bench_custom_interleaved(meta: dict, ctrl_name: str, passes: int = 3) -> list[dict]:
    rng = random.Random(20261218)
    cands = [n for n in meta if n != ctrl_name]
    records = []
    print(f"\n=== Custom WebGPU Engine (htd/bench/bench_gpu.mjs): {len(cands)} cands + {ctrl_name} x {passes} passes ===", flush=True)
    for p in range(passes):
        wait_mem(2200.0, max_load=4.0)
        order = cands[:]
        rng.shuffle(order)
        jobs = [{"url": meta[ctrl_name]["core_url"], "warm": 2, "reps": 1, "profile": False, "f16": True, "halfConv": True, "halfGemm": False}]
        tags = [("warm", None)]
        jobs.append({"url": meta[ctrl_name]["core_url"], "warm": 2, "reps": 5, "profile": False, "f16": True, "halfConv": True, "halfGemm": False})
        tags.append(("ctrl", 0))
        bi = 0
        for i in range(0, len(order), 2):
            for n in order[i : i + 2]:
                jobs.append({"url": meta[n]["core_url"], "warm": 2, "reps": 5, "profile": False, "f16": True, "halfConv": True, "halfGemm": False})
                tags.append(("cand", (n, bi)))
            bi += 1
            jobs.append({"url": meta[ctrl_name]["core_url"], "warm": 1, "reps": 5, "profile": False, "f16": True, "halfConv": True, "halfGemm": False})
            tags.append(("ctrl", bi))

        jf = os.path.join(WORK_DIR, f"custom_p{p}.json")
        json.dump(jobs, open(jf, "w"))
        proc = subprocess.run(["node", os.path.join(ROOT, "htd", "bench", "bench_gpu.mjs"), jf], cwd=ROOT, capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout)

        ctrl_ms = {val: res["msMedian"] for (kind, val), res in zip(tags, out) if kind == "ctrl"}
        pass_ctrl_med = float(np.median(list(ctrl_ms.values())))
        print(f"  [Custom p{p}] ctrl brackets={[round(ctrl_ms[k],1) for k in sorted(ctrl_ms)]} (med={pass_ctrl_med:.1f} ms)", flush=True)
        records.append({"engine": "custom_webgpu_fp16", "pass": p, "name": ctrl_name, "ms_raw": pass_ctrl_med, "ref_ms": pass_ctrl_med, "ratio": 1.0, "flops": out[1].get("flops")})
        for (kind, val), res in zip(tags, out):
            if kind == "cand":
                n, bi_c = val
                ref = 0.5 * (ctrl_ms[bi_c] + ctrl_ms[bi_c + 1])
                ms = res.get("msMedian")
                ratio = ms / ref if ms else None
                records.append({"engine": "custom_webgpu_fp16", "pass": p, "name": n, "ms_raw": ms, "ref_ms": round(ref, 2), "ratio": round(ratio, 4) if ratio else None, "flops": res.get("flops"), "error": res.get("error")})
                print(f"    {n:22s} ms={ms:6.1f} ref={ref:6.1f} ratio={ratio:.3f}", flush=True)
    return records


def bench_litert_interleaved(meta: dict, ctrl_name: str, passes: int = 3) -> list[dict]:
    rng = random.Random(20261219)
    cands = [n for n in meta if n != ctrl_name]
    records = []
    print(f"\n=== LiteRT.js WebGPU fp16 (bench/litert_bench.mjs): {len(cands)} cands + {ctrl_name} x {passes} passes ===", flush=True)
    for p in range(passes):
        wait_mem(2400.0, max_load=4.0)
        order = cands[:]
        rng.shuffle(order)
        seq = [("ctrl", 0)]
        bi = 0
        for i in range(0, len(order), 3):
            for n in order[i : i + 3]:
                seq.append(("cand", (n, bi)))
            bi += 1
            seq.append(("ctrl", bi))

        ctrl_ms = {}
        cand_res = []
        for kind, val in seq:
            n = ctrl_name if kind == "ctrl" else val[0]
            m = meta[n]
            jf = os.path.join(WORK_DIR, "lrt_one.json")
            json.dump([{"name": n, "tflite": m["tflite"], "ref": m["ref_rel"], "dims": [1, 4, m["dim_f"], 336], "accel": "webgpu", "warm": 2, "reps": 5}], open(jf, "w"))
            proc = subprocess.run(["node", os.path.join(ROOT, "bench", "litert_bench.mjs"), jf, "--passes=1"], cwd=ROOT, capture_output=True, text=True, check=True)
            rec = next(json.loads(l) for l in proc.stdout.splitlines() if l.strip().startswith("{"))
            if kind == "ctrl":
                ctrl_ms[val] = rec.get("msMedian")
            else:
                cand_res.append((val[0], val[1], rec))

        ok_ctrls = [v for v in ctrl_ms.values() if v is not None]
        pass_ctrl_med = float(np.median(ok_ctrls))
        print(f"  [LiteRT p{p}] ctrl brackets={[round(ctrl_ms[k],1) for k in sorted(ctrl_ms) if ctrl_ms[k]]} (med={pass_ctrl_med:.1f} ms)", flush=True)
        records.append({"engine": "litert_webgpu_fp16", "pass": p, "name": ctrl_name, "ms_raw": pass_ctrl_med, "ref_ms": pass_ctrl_med, "ratio": 1.0})
        for n, bi_c, rec in cand_res:
            c0, c1 = ctrl_ms.get(bi_c), ctrl_ms.get(bi_c + 1)
            ref = 0.5 * (c0 + c1) if (c0 and c1) else (c0 or c1 or pass_ctrl_med)
            ms = rec.get("msMedian")
            ratio = ms / ref if ms else None
            records.append({"engine": "litert_webgpu_fp16", "pass": p, "name": n, "ms_raw": ms, "ref_ms": round(ref, 2), "ratio": round(ratio, 4) if ratio else None, "snr": rec.get("snr"), "nonFinite": rec.get("nonFinite"), "error": rec.get("error")})
            r_s = f"{ratio:.3f}" if ratio is not None else "err"
            print(f"    {n:22s} ms={ms} ref={ref:6.1f} ratio={r_s} snr={rec.get('snr')} nf={rec.get('nonFinite')}", flush=True)
    return records


def summarize(records: list[dict], meta: dict, ctrl_name: str, out_jsonl: str):
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    out_rows = []
    for eng in ("custom_webgpu_fp16", "litert_webgpu_fp16"):
        sub = [r for r in records if r["engine"] == eng]
        ctrl_recs = [r for r in sub if r["name"] == ctrl_name and r.get("ms_raw")]
        ctrl_base = float(np.median([r["ms_raw"] for r in ctrl_recs]))
        by_n = {}
        for r in sub:
            by_n.setdefault(r["name"], []).append(r)
        print(f"\n=== SUMMARY ({eng}, ctrl={ctrl_name} baseline={ctrl_base:.1f} ms) ===")
        for n, rs in sorted(by_n.items(), key=lambda kv: np.median([x["ratio"] for x in kv[1] if x.get("ratio")]) if any(x.get("ratio") for x in kv[1]) else 99):
            ratios = [x["ratio"] for x in rs if x.get("ratio") is not None]
            raws = [x["ms_raw"] for x in rs if x.get("ms_raw") is not None]
            if not ratios:
                continue
            med_ratio = float(np.median(ratios))
            norm_ms = round(ctrl_base * med_ratio, 2)
            snrs = [x["snr"] for x in rs if x.get("snr") is not None]
            row = {
                "timestamp": ts,
                "engine": eng,
                "name": n,
                "kind": meta[n]["kind"],
                "dim_f": meta[n]["dim_f"],
                "ctrl_name": ctrl_name,
                "ctrl_base_ms": round(ctrl_base, 2),
                "ratio_median": round(med_ratio, 4),
                "ratio_passes": ratios,
                "ms_norm": norm_ms,
                "ms_raw_passes": raws,
                "x_rt": round(CHUNK_SEC / (norm_ms / 1000.0), 2),
                "flops": next((x.get("flops") for x in rs if x.get("flops")), None),
                "webgpu_fp16_snr": round(float(np.median(snrs)), 2) if snrs else None,
            }
            out_rows.append(row)
            print(f"  {n:22s} ({meta[n]['kind']:13s}) norm={norm_ms:6.1f} ms ({row['x_rt']:5.1f}x) | ratios={[round(x,3) for x in ratios]} | snr={row['webgpu_fp16_snr']}")

    with open(out_jsonl, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    print(f"\nWrote {len(out_rows)} speed records to {out_jsonl}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest_json", required=True, help="JSON list of {name, run_dir, dim_f}")
    ap.add_argument("--ctrl", default="HTD_11k_Full")
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(OUT_DIR, "speeds.jsonl"))
    a = ap.parse_args()

    v2_list = [(x["name"], x["run_dir"], int(x["dim_f"])) for x in json.load(open(a.manifest_json))]
    meta = build_manifest(v2_list)
    recs_c = bench_custom_interleaved(meta, a.ctrl, passes=a.passes)
    recs_l = bench_litert_interleaved(meta, a.ctrl, passes=a.passes)
    json.dump({"custom_webgpu_fp16": recs_c, "litert_webgpu_fp16": recs_l}, open(os.path.join(WORK_DIR, "raw_speeds.json"), "w"), indent=2)
    summarize(recs_c + recs_l, meta, a.ctrl, a.out)


if __name__ == "__main__":
    main()
