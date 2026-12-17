"""Task 5: Interleaved-control speed benchmark on Vega 8 (Custom WebGPU engine + LiteRT.js WebGPU fp16).

Brackets candidates tightly with control runs (ctrl -> cand -> ... -> ctrl) in 3 shuffled passes
so shared-host APU clock drift cancels out. Covers:
  - Borderline single cuts (dec_no_bot2, ffn2x, tpool4, gn_fixed, gn_highres)
  - tpool x FFN combos (tp4_ffn2x, tp4_ffn2x_gn)
  - gn_fixed x band combos (1536 live/gn_all/gn_highres/tp4_ffn2x_gn, 768 tp4_ffn2x_gn)
  - width x kernel tiling combos (c3=256/D384 at 1024 & 1536, c0=32, dec L0-1 1x1 rewrite)

Exports each new shape in an isolated subprocess (one at a time, <2 GB RAM) and saves results to
results/ablation/speeds_interleaved.jsonl.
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

ROOT = "/home/kendell/Code/dichroic"
sys.path.insert(0, ROOT)
from htd.ablation_prep_r1 import make_ctrl

ABL = os.path.join(ROOT, "results", "ablation")
WORK_OLD = os.path.join(ABL, "_bench_work")
WORK_V2 = os.path.join(ABL, "_bench_v2")
HTD_MODELS = os.path.join(ROOT, "htd", "models", "ablation_v2")
OUT_JSONL = os.path.join(ABL, "speeds_interleaved.jsonl")
CALIB_WAV = os.path.join(ROOT, "data/musdb/BKS_-_Bulldozer/mixture.flac")
CHECK_WAV = os.path.join(ROOT, "data/musdb/AM_Contra_-_Heart_Peripheral/mixture.flac")
CHUNK_SEC = 335 * 1024 / 44100.0


def avail_mb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def load_1m() -> float:
    with open("/proc/loadavg") as f:
        return float(f.read().split()[0])


def wait_mem(min_mb: float = 2500.0, max_load: float | None = None, max_wait_s: int = 420):
    t0 = time.time()
    while True:
        mb, ld = avail_mb(), load_1m()
        ok_m = mb >= min_mb
        ok_l = (max_load is None) or (ld <= max_load) or ((time.time() - t0) > max_wait_s)
        if ok_m and ok_l:
            return
        print(f"Waiting for headroom: MemAvail={mb:.0f} MB, load1m={ld:.2f}...", flush=True)
        time.sleep(15)


# All 16 shapes: (name, reuse_old_name_or_None, HtdConfig)
SHAPES = [
    # Control + borderline single cuts (reuse trained exports from WORK_OLD!)
    ("ctrl",               "ctrl",          make_ctrl()),
    ("dec_no_bot2",        "dec_no_bot2",   make_ctrl(dconv_dec=("full", "full", "none", "none"))),
    ("ffn2x",              "ffn2x",         make_ctrl(t_hidden_scale=2.0)),
    ("tpool4",             "tpool4",        make_ctrl(tpool=4)),
    ("gn_fixed",           "gn_fixed",      make_ctrl(dconv_enc=("gn_fixed",)*4, dconv_dec=("gn_fixed",)*4)),
    ("gn_highres",         None,            make_ctrl(dconv_enc=("gn_fixed", "gn_fixed", "full", "full"), dconv_dec=("gn_fixed", "gn_fixed", "full", "full"))),
    # tpool x FFN combos
    ("tp4_ffn2x",          "pair_tp4_ffn2x", make_ctrl(tpool=4, t_hidden_scale=2.0)),
    ("tp4_ffn2x_gn",       None,            make_ctrl(tpool=4, t_hidden_scale=2.0, dconv_enc=("gn_fixed",)*4, dconv_dec=("gn_fixed",)*4)),
    # gn_fixed x band combos
    ("band_1536",          "band_1536",     make_ctrl(dim_f=1536)),
    ("1536_gn_all",        None,            make_ctrl(dim_f=1536, dconv_enc=("gn_fixed",)*4, dconv_dec=("gn_fixed",)*4)),
    ("1536_gn_highres",    None,            make_ctrl(dim_f=1536, dconv_enc=("gn_fixed", "gn_fixed", "full", "full"), dconv_dec=("gn_fixed", "gn_fixed", "full", "full"))),
    ("1536_tp4_ffn2x_gn",  None,            make_ctrl(dim_f=1536, tpool=4, t_hidden_scale=2.0, dconv_enc=("gn_fixed",)*4, dconv_dec=("gn_fixed",)*4)),
    ("768_tp4_ffn2x_gn",   None,            make_ctrl(dim_f=768, tpool=4, t_hidden_scale=2.0, dconv_enc=("gn_fixed",)*4, dconv_dec=("gn_fixed",)*4)),
    # width x kernel tiling combos
    ("1024_c3_256_D384",   None,            make_ctrl(chs=(48, 96, 192, 256), bot_dim=384, t_heads=6)),
    ("1024_c0_32",         None,            make_ctrl(chs=(32, 96, 192, 384))),
    ("1024_dec1x1_L01",    None,            make_ctrl(dec_rw_k=(1, 1, 3, 3))),
    ("1536_c3_256_D384",   None,            make_ctrl(dim_f=1536, chs=(48, 96, 192, 256), bot_dim=384, t_heads=6)),
]


def export_one_new(name: str, cfg_dict: dict, out_dir: str, core_dst: str, ref_prefix: str):
    """Export an arbitrary HtdConfig (random weights, speed-identical) to core.onnx, model.tflite, and ref in an isolated subprocess."""
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(core_dst), exist_ok=True)
    os.makedirs(os.path.dirname(ref_prefix), exist_ok=True)
    cfg_p = os.path.join(out_dir, "cfg.json")
    json.dump(cfg_dict, open(cfg_p, "w"))
    pt_p = os.path.join(out_dir, "rand.pt")

    helper = f"""
import gc, json, os, sys, torch
sys.path.insert(0, {ROOT!r})
from htd.arch import HtdConfig, SpectralHTDemucsVoc, export_onnx
torch.manual_seed(0)
cfg = HtdConfig.from_dict(json.load(open({cfg_p!r})))
m = SpectralHTDemucsVoc(cfg).eval()
export_onnx(m, {core_dst!r}, fold_gn=True)
torch.save({{"cfg": cfg.to_dict(), "model": m.state_dict()}}, {pt_p!r})
"""
    subprocess.run([sys.executable, "-c", helper], cwd=ROOT, check=True)
    subprocess.run(
        [sys.executable, os.path.join(ROOT, "src", "htd_export.py"), pt_p, name, out_dir, "--pt", "--calib", CALIB_WAV, "--check", CHECK_WAV],
        cwd=ROOT, check=True,
    )
    os.remove(pt_p)
    subprocess.run(
        [sys.executable, os.path.join(ROOT, "bench", "make_ref.py"), os.path.join(out_dir, "model.onnx"), CHECK_WAV, ref_prefix],
        cwd=ROOT, check=True,
    )


def prepare_all() -> dict[str, dict]:
    os.makedirs(WORK_V2, exist_ok=True)
    os.makedirs(HTD_MODELS, exist_ok=True)
    meta = {}
    for name, reuse, cfg in SHAPES:
        cdict = cfg.to_dict()
        if reuse is not None:
            tfl = os.path.join(WORK_OLD, reuse, "model.tflite")
            ref_p = os.path.join(WORK_OLD, "refs", reuse)
            core_p = os.path.join(ROOT, "htd", "models", "ablation", f"{reuse}.onnx")
            assert os.path.exists(tfl) and os.path.exists(core_p), f"Missing reused export for {reuse}"
        else:
            out_dir = os.path.join(WORK_V2, name)
            tfl = os.path.join(out_dir, "model.tflite")
            ref_p = os.path.join(WORK_V2, "refs", name)
            core_p = os.path.join(HTD_MODELS, f"{name}.onnx")
            if not (os.path.exists(tfl) and os.path.exists(core_p) and os.path.exists(ref_p + ".in.f32")):
                wait_mem(2500.0)
                print(f"[EXPORT v2] {name} (dim_f={cfg.dim_f}, MemAvail={avail_mb():.0f} MB)", flush=True)
                export_one_new(name, cdict, out_dir, core_p, ref_p)
            else:
                print(f"[EXPORT v2] {name} already ready", flush=True)

        meta[name] = {
            "name": name,
            "dim_f": cfg.dim_f,
            "cfg": cdict,
            "tflite": os.path.relpath(tfl, ROOT),
            "ref_rel": os.path.relpath(ref_p, ROOT),
            "core_url": "/" + os.path.relpath(core_p, os.path.join(ROOT, "htd")),
        }
    return meta


def bench_custom_interleaved(meta: dict, passes: int = 3) -> list[dict]:
    """In each pass, shuffle candidates and bracket EVERY 2 candidates with ctrl:
       warmup_ctrl, ctrl_0, c1, c2, ctrl_1, c3, c4, ctrl_2, ...
    For c1, c2 between ctrl_k and ctrl_{k+1}, ref = 0.5*(ctrl_k + ctrl_{k+1}), ratio = ms / ref.
    """
    rng = random.Random(20261217)
    cands = [n for n in meta if n != "ctrl"]
    records = []
    print(f"\n=== Custom WebGPU Engine: Interleaved-Control Benchmark ({len(cands)} cands x {passes} passes) ===", flush=True)
    for p in range(passes):
        wait_mem(2500.0, max_load=4.0)
        order = cands[:]
        rng.shuffle(order)
        jobs = [{"url": meta["ctrl"]["core_url"], "warm": 2, "reps": 1, "profile": False, "f16": True, "halfConv": True, "halfGemm": False}]
        tags = [("warm", None)]
        # Group into chunks of 2 candidates, bracketed by ctrl before & after
        jobs.append({"url": meta["ctrl"]["core_url"], "warm": 2, "reps": 5, "profile": False, "f16": True, "halfConv": True, "halfGemm": False})
        tags.append(("ctrl", 0))
        b_idx = 0
        for i in range(0, len(order), 2):
            pair = order[i : i + 2]
            for n in pair:
                jobs.append({"url": meta[n]["core_url"], "warm": 2, "reps": 5, "profile": False, "f16": True, "halfConv": True, "halfGemm": False})
                tags.append(("cand", (n, b_idx)))
            b_idx += 1
            jobs.append({"url": meta["ctrl"]["core_url"], "warm": 1, "reps": 5, "profile": False, "f16": True, "halfConv": True, "halfGemm": False})
            tags.append(("ctrl", b_idx))

        jf = os.path.join(WORK_V2, f"custom_interleaved_p{p}.json")
        json.dump(jobs, open(jf, "w"))
        proc = subprocess.run(["node", os.path.join(ROOT, "htd", "bench", "bench_gpu.mjs"), jf], cwd=ROOT, capture_output=True, text=True, check=True)
        out = json.loads(proc.stdout)

        ctrl_ms = {}
        for (kind, val), res in zip(tags, out):
            if kind == "ctrl":
                ctrl_ms[val] = res["msMedian"]

        pass_ctrl_med = float(np.median(list(ctrl_ms.values())))
        print(f"  [Custom p{p}] ctrl brackets={[round(ctrl_ms[k],1) for k in sorted(ctrl_ms)]} (med={pass_ctrl_med:.1f} ms)", flush=True)
        records.append({"engine": "custom_webgpu_fp16", "pass": p, "name": "ctrl", "ms_raw": pass_ctrl_med, "ref_ms": pass_ctrl_med, "ratio": 1.0, "flops": out[1].get("flops")})
        for (kind, val), res in zip(tags, out):
            if kind == "cand":
                n, bi = val
                ref = 0.5 * (ctrl_ms[bi] + ctrl_ms[bi + 1])
                ms = res.get("msMedian")
                ratio = ms / ref if ms else None
                records.append({"engine": "custom_webgpu_fp16", "pass": p, "name": n, "ms_raw": ms, "ref_ms": round(ref, 2), "ratio": round(ratio, 4) if ratio else None, "flops": res.get("flops"), "error": res.get("error")})
                print(f"    {n:20s} ms={ms:6.1f} ref={ref:6.1f} ratio={ratio:.3f} (saved={(1-ratio)*100:+5.1f}%)", flush=True)
    return records


def bench_litert_interleaved(meta: dict, passes: int = 3) -> list[dict]:
    """Run LiteRT.js WebGPU fp16 with ctrl interleaved every 3 candidates in each pass (fresh browser per job via litert_bench.mjs --passes=1)."""
    rng = random.Random(20261218)
    cands = [n for n in meta if n != "ctrl"]
    records = []
    print(f"\n=== LiteRT.js WebGPU fp16: Interleaved-Control Benchmark ({len(cands)} cands x {passes} passes) ===", flush=True)
    for p in range(passes):
        wait_mem(2600.0, max_load=4.0)
        order = cands[:]
        rng.shuffle(order)
        # Note: litert_bench.mjs shuffles its input list! So run one small bracketed group or call litert_bench.mjs per item in exact interleaved order!
        # Calling litert_bench.mjs --passes=1 on 1 job at a time gives EXACT interleaved order with zero extra overhead (litert_bench.mjs spawns 1 browser per job anyway!).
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
            n = "ctrl" if kind == "ctrl" else val[0]
            m = meta[n]
            jf = os.path.join(WORK_V2, "lrt_one.json")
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
        records.append({"engine": "litert_webgpu_fp16", "pass": p, "name": "ctrl", "ms_raw": pass_ctrl_med, "ref_ms": pass_ctrl_med, "ratio": 1.0})
        for n, bi_c, rec in cand_res:
            c0, c1 = ctrl_ms.get(bi_c), ctrl_ms.get(bi_c + 1)
            ref = 0.5 * (c0 + c1) if (c0 and c1) else (c0 or c1 or pass_ctrl_med)
            ms = rec.get("msMedian")
            ratio = ms / ref if ms else None
            records.append({"engine": "litert_webgpu_fp16", "pass": p, "name": n, "ms_raw": ms, "ref_ms": round(ref, 2), "ratio": round(ratio, 4) if ratio else None, "snr": rec.get("snr"), "fallback": rec.get("fallback"), "error": rec.get("error")})
            r_s = f"{ratio:.3f}" if ratio is not None else "err"
            print(f"    {n:20s} ms={ms} ref={ref:6.1f} ratio={r_s} snr={rec.get('snr')} err={rec.get('error')}", flush=True)
    return records


def summarize(records: list[dict], meta: dict, out_jsonl: str):
    ts = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    out_rows = []
    for eng in ("custom_webgpu_fp16", "litert_webgpu_fp16"):
        sub = [r for r in records if r["engine"] == eng]
        ctrl_recs = [r for r in sub if r["name"] == "ctrl" and r.get("ms_raw")]
        ctrl_base = float(np.median([r["ms_raw"] for r in ctrl_recs])) if ctrl_recs else None
        by_n = {}
        for r in sub:
            by_n.setdefault(r["name"], []).append(r)
        print(f"\n=== SUMMARY ({eng}, ctrl baseline={ctrl_base:.1f} ms) ===")
        for n, rs in sorted(by_n.items(), key=lambda kv: np.median([x["ratio"] for x in kv[1] if x.get("ratio")]) if any(x.get("ratio") for x in kv[1]) else 99):
            ratios = [x["ratio"] for x in rs if x.get("ratio") is not None]
            raws = [x["ms_raw"] for x in rs if x.get("ms_raw") is not None]
            if not ratios:
                continue
            med_ratio = float(np.median(ratios))
            norm_ms = round(ctrl_base * med_ratio, 2)
            saved_ms = round(ctrl_base - norm_ms, 2)
            saved_pct = round((1.0 - med_ratio) * 100.0, 2)
            row = {
                "timestamp": ts,
                "engine": eng,
                "name": n,
                "dim_f": meta[n]["dim_f"],
                "cfg": meta[n]["cfg"],
                "ctrl_base_ms": round(ctrl_base, 2),
                "ratio_median": round(med_ratio, 4),
                "ratio_passes": ratios,
                "ms_norm": norm_ms,
                "ms_raw_passes": raws,
                "ms_saved_vs_ctrl": saved_ms,
                "pct_saved_vs_ctrl": saved_pct,
                "x_rt": round(CHUNK_SEC / (norm_ms / 1000.0), 2),
                "flops": next((x.get("flops") for x in rs if x.get("flops")), None),
            }
            out_rows.append(row)
            print(f"  {n:20s} norm={norm_ms:6.1f} ms ({row['x_rt']:5.1f}x) | saved={saved_ms:+7.1f} ms ({saved_pct:+5.1f}%) | ratios={[round(x,3) for x in ratios]}")

    with open(out_jsonl, "w") as f:
        for r in out_rows:
            f.write(json.dumps(r) + "\n")
    print(f"\nWrote {len(out_rows)} interleaved speed records to {out_jsonl}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--out", default=OUT_JSONL)
    a = ap.parse_args()
    meta = prepare_all()
    recs_c = bench_custom_interleaved(meta, passes=a.passes)
    recs_l = bench_litert_interleaved(meta, passes=a.passes)
    json.dump({"custom_webgpu_fp16": recs_c, "litert_webgpu_fp16": recs_l}, open(os.path.join(WORK_V2, "raw_interleaved.json"), "w"), indent=2)
    summarize(recs_c + recs_l, meta, a.out)


if __name__ == "__main__":
    main()
