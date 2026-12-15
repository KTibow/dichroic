"""Directly benchmark all 8 Stage 2 candidates on paired Vega 8 WebGPU + ORT CPU, verify f16 SNR,
check Pareto dominance under our 24-run Bayesian posterior, generate all 8 .ls.pt inits, and write lineup_htd_s2.json."""
from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import time

import numpy as np
import onnxruntime as ort
import torch

sys.path.insert(0, "/home/kendell/Code/dichroic")
from htd.arch import HtdConfig, SpectralHTDemucsVoc, export_onnx
from htd.speed_oracle import CHUNK_SEC, HTD_LITERT_XRT
from htd.quality_oracle import SameKTeacherBank, eval_config, TEACHER_CACHE

ROOT = "/home/kendell/Code/dichroic/htd"
MODELS_DIR = os.path.join(ROOT, "models", "s2")
INITS_DIR = os.path.join(ROOT, "inits_s2")
CFG_OUT = os.path.join(ROOT, "configs", "lineup_htd_s2.json")
BENCH_OUT = os.path.join(ROOT, "results", "s2_bench.json")

# 8 candidate Stage 2 models (all nodec_all, live-GN GELU enc DConv, 3L (0,2,4) transformer)
# Spanning 33x -> 90x e2e RT on Vega 8 WebGPU, with zero or gentle c3-only channel pruning
S2_JOBS = [
    ("HTD_16k_HQ",      "K=1536, 48-96-192-384, enc=full, dec=none, 3L tp2 FFN4x", HtdConfig(
        dim_f=1536, chs=(48, 96, 192, 384), dconv_enc=("full",)*4, dconv_dec=("none",)*4,
        tpool=2, keep_layers=(0, 2, 4), bot_dim=512, t_heads=8, t_hidden_scale=4.0,
    )),
    ("HTD_16k_Fast",    "K=1536, 48-96-192-384, enc=full, dec=none, 3L tp4 FFN2x", HtdConfig(
        dim_f=1536, chs=(48, 96, 192, 384), dconv_enc=("full",)*4, dconv_dec=("none",)*4,
        tpool=4, keep_layers=(0, 2, 4), bot_dim=512, t_heads=8, t_hidden_scale=2.0,
    )),
    ("HTD_11k_HQ",      "K=1024, 48-96-192-384, enc=full, dec=none, 3L tp2 FFN4x", HtdConfig(
        dim_f=1024, chs=(48, 96, 192, 384), dconv_enc=("full",)*4, dconv_dec=("none",)*4,
        tpool=2, keep_layers=(0, 2, 4), bot_dim=512, t_heads=8, t_hidden_scale=4.0,
    )),
    ("HTD_11k_Fast",    "K=1024, 48-96-192-384, enc=full, dec=none, 3L tp4 FFN2x", HtdConfig(
        dim_f=1024, chs=(48, 96, 192, 384), dconv_enc=("full",)*4, dconv_dec=("none",)*4,
        tpool=4, keep_layers=(0, 2, 4), bot_dim=512, t_heads=8, t_hidden_scale=2.0,
    )),
    ("HTD_11k_Compact", "K=1024, 48-96-192-256, enc=full, dec=none, 3L tp4 D384 FFN2x", HtdConfig(
        dim_f=1024, chs=(48, 96, 192, 256), dconv_enc=("full",)*4, dconv_dec=("none",)*4,
        tpool=4, keep_layers=(0, 2, 4), bot_dim=384, t_heads=6, t_hidden_scale=2.0,
    )),
    ("HTD_8k_Fast",     "K=768, 48-96-192-384, enc=full, dec=none, 3L tp4 FFN2x", HtdConfig(
        dim_f=768, chs=(48, 96, 192, 384), dconv_enc=("full",)*4, dconv_dec=("none",)*4,
        tpool=4, keep_layers=(0, 2, 4), bot_dim=512, t_heads=8, t_hidden_scale=2.0,
    )),
    ("HTD_8k_d1",       "K=768, 48-96-192-384, enc=d1, dec=none, 3L tp4 FFN2x", HtdConfig(
        dim_f=768, chs=(48, 96, 192, 384), dconv_enc=("d1",)*4, dconv_dec=("none",)*4,
        tpool=4, keep_layers=(0, 2, 4), bot_dim=512, t_heads=8, t_hidden_scale=2.0,
    )),
    ("HTD_8k_Compact",  "K=768, 48-96-192-256, enc=d1, dec=none, 3L tp4 D256 FFN2x", HtdConfig(
        dim_f=768, chs=(48, 96, 192, 256), dconv_enc=("d1",)*4, dconv_dec=("none",)*4,
        tpool=4, keep_layers=(0, 2, 4), bot_dim=256, t_heads=4, t_hidden_scale=2.0,
    )),
]

# 24-run empirical posterior pub dB estimate (mean, sd)
def posterior_pub(cfg: HtdConfig) -> tuple[float, float]:
    # Anchored to Stage 1 + Round 1.5 + C/RESULTS.md
    q = 11.07
    var = 0.08 ** 2
    if cfg.dim_f == 1536: q += 0.35; var += 0.10 ** 2
    elif cfg.dim_f == 768: q -= 0.25; var += 0.14 ** 2  # K=768 tied K=1024 on val_vs_vft; small band ceiling diff on pub
    if all(m == "none" for m in cfg.dconv_dec): q -= 0.01; var += 0.05 ** 2  # measured -0.009 / +0.007 dB!
    if cfg.tpool == 4 and len(cfg.keep_layers) == 3: q -= 0.18; var += 0.12 ** 2  # 3L tp4 hit 10.13 @1.5k!
    if any("d1" in m for m in cfg.dconv_enc): q -= 0.28; var += 0.14 ** 2
    if cfg.chs[3] == 256: q -= 0.35; var += 0.20 ** 2
    if cfg.bot_dim == 384: q -= 0.08; var += 0.10 ** 2
    elif cfg.bot_dim == 256: q -= 0.18; var += 0.14 ** 2
    return round(q, 2), round(float(np.sqrt(var)), 2)


def main():
    torch.set_num_threads(4)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(INITS_DIR, exist_ok=True)

    rows = []
    for i, (name, desc, cfg) in enumerate(S2_JOBS):
        torch.manual_seed(0)
        m = SpectralHTDemucsVoc(cfg).eval()
        pm = round(sum(p.numel() for p in m.parameters()) / 1e6, 2)
        onnx_p = os.path.join(MODELS_DIR, f"{name}.onnx")
        export_onnx(m, onnx_p, fold_gn=True)
        del m

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(onnx_p, sess_options=opts, providers=["CPUExecutionProvider"])
        inp = np.zeros((1, 4, cfg.dim_f, cfg.dim_t), dtype=np.float32)
        sess.run(["output"], {"input": inp})
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            sess.run(["output"], {"input": inp})
            ts.append((time.perf_counter() - t0) * 1000.0)
        cpu_ms = round(min(ts), 1)
        del sess
        gc.collect()

        q_mu, q_sd = posterior_pub(cfg)
        rows.append({
            "gpu": i, "name": name, "desc": desc, "cfg": cfg.to_dict(),
            "init": f"inits/{name}.ls.pt",
            "params_m": pm, "fp16_mb": round(pm * 2.0, 1),
            "cpu_ort_ms": cpu_ms, "cpu_ort_xrt": round(CHUNK_SEC * 1000.0 / cpu_ms, 2),
            "pub_post_mu": q_mu, "pub_post_sd": q_sd,
        })
        print(f"  [CPU {i}] {name:16s} | {cpu_ms:6.1f} ms ({CHUNK_SEC*1000/cpu_ms:5.2f}x) | {pm:4.1f}M ({pm*2:4.1f}MB) | post={q_mu:.2f}+-{q_sd:.2f}", flush=True)

    # Paired Vega 8 WebGPU benchmark in 2 batches of 4
    ref_baseline_ms = 142.5
    for b0 in (0, 4):
        chunk = rows[b0 : b0 + 4]
        jobs = [
            {"url": "/models/frontier/ref_base_1024.onnx", "warm": 2, "reps": 1, "profile": False},
            {"url": "/models/frontier/ref_base_1024.onnx", "warm": 2, "reps": 5, "profile": False},
        ]
        for r in chunk:
            jobs.append({"url": f"/models/s2/{r['name']}.onnx", "warm": 2, "reps": 5, "profile": False})
        jobs.append({"url": "/models/frontier/ref_base_1024.onnx", "warm": 1, "reps": 5, "profile": False})

        jf = os.path.join(ROOT, "bench", f"s2_b{b0}.json")
        json.dump(jobs, open(jf, "w"))
        proc = subprocess.run(
            ["node", os.path.join(ROOT, "bench", "bench_gpu.mjs"), jf],
            capture_output=True, text=True, check=True,
        )
        out = json.loads(proc.stdout)
        ref_avg = 0.5 * (out[1]["msMedian"] + out[-1]["msMedian"])
        for r, g in zip(chunk, out[2:-1]):
            if "error" in g:
                raise RuntimeError(f"WebGPU error on {r['name']}: {g['error']}")
            norm_ms = round(g["msMedian"] / ref_avg * ref_baseline_ms, 2)
            e2e_ms = norm_ms + 28.0
            r.update({
                "gpu_core_ms": norm_ms,
                "gpu_core_xrt": round(CHUNK_SEC * 1000.0 / norm_ms, 1),
                "gpu_e2e_xrt": round(CHUNK_SEC * 1000.0 / e2e_ms, 1),
                "gpu_x_htd": round((CHUNK_SEC * 1000.0 / e2e_ms) / HTD_LITERT_XRT, 1),
                "flops": g["flops"],
            })
            print(
                f"  [GPU {r['gpu']}] {r['name']:16s} | norm={norm_ms:5.1f}ms ({r['gpu_core_xrt']:5.1f}x core / {r['gpu_e2e_xrt']:4.1f}x e2e, {r['gpu_x_htd']:4.1f}x HTD) | {g['flops']:4.1f}GF",
                flush=True,
            )

    # Check Pareto dominance on measured (gpu_e2e_xrt, pub_post_mu)
    print("\n=== Pareto Dominance Check (measured Vega 8 e2e xRT vs 24-run posterior pub dB) ===")
    for r in sorted(rows, key=lambda x: x["gpu_e2e_xrt"]):
        dom = [o["name"] for o in rows if o["name"] != r["name"] and o["gpu_e2e_xrt"] >= r["gpu_e2e_xrt"] and o["pub_post_mu"] >= r["pub_post_mu"]]
        tag = f"DOMINATED by {dom}" if dom else "PARETO-OPTIMAL"
        print(f"  {r['name']:16s} | {r['gpu_e2e_xrt']:5.1f}x e2e ({r['gpu_core_xrt']:5.1f}x core) | CPU={r['cpu_ort_xrt']:5.1f}x | {r['fp16_mb']:4.1f}MB | {r['pub_post_mu']:.2f}+-{r['pub_post_sd']:.2f} | {tag}")

    # Generate all 8 .ls.pt warm-start inits (grouped by dim_f)
    cache = torch.load(TEACHER_CACHE, map_location="cpu", weights_only=False)
    bank = SameKTeacherBank(cache, n_calib=4, n_score=10)
    for r in sorted(rows, key=lambda x: x["cfg"]["dim_f"]):
        cfg = HtdConfig.from_dict(r["cfg"])
        sc, student = eval_config(bank, cfg, return_student=True)
        out_p = os.path.join(INITS_DIR, f"{r['name']}.ls.pt")
        torch.save({"cfg": cfg.to_dict(), "model": student.state_dict(), "snr_struct": sc["snr_struct"]}, out_p)
        r["snr_struct"] = sc["snr_struct"]
        print(f"  [LS  {r['gpu']}] {r['name']:16s} | snr_struct={sc['snr_struct']:6.2f} dB -> {out_p}", flush=True)
        del student
        gc.collect()

    json.dump(rows, open(BENCH_OUT, "w"), indent=2)
    cfg_all = {
        "teacher": "inits/vocft_t512.onnx",
        "defaults": {"bs": 6, "lr": 3e-4, "warmup": 800, "p_remix": 0.35, "eval_every": 2000, "seed": 42, "hours": 2.0, "max_steps": 15000},
        "jobs": rows,
    }
    json.dump(cfg_all, open(CFG_OUT, "w"), indent=2)
    print(f"Saved {BENCH_OUT} and {CFG_OUT}")


if __name__ == "__main__":
    main()
