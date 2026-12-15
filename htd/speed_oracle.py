"""Multi-device Speed Oracle for SpectralHTDemucsVoc (custom WebGPU + CPU + T4 roofline).

Generates a 22-config calibration sweep spanning the full pruning space, measures real wall-clock
ms on Vega 8 WebGPU (htdgpu.js) and ORT CPU (4 threads), and fits NNLS per-op cost models.

Usage:
    python htd/speed_oracle.py --sweep   # export 22 configs, bench WebGPU + CPU, fit NNLS
    python htd/speed_oracle.py --fit     # refit NNLS from saved measurements
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any

import numpy as np
from scipy.optimize import nnls

sys.path.insert(0, "/home/kendell/Code/dichroic")
from htd.arch import HtdConfig, SpectralHTDemucsVoc, export_onnx

ROOT = "/home/kendell/Code/dichroic/htd"
SWEEP_DIR = os.path.join(ROOT, "models", "sweep")
RESULTS_PATH = os.path.join(ROOT, "results", "speed_sweep.json")
MODEL_PATH = os.path.join(ROOT, "results", "speed_oracle.json")

CHUNK_SEC = 1024 * 335 / 44100.0  # 7.77868 s

# Reference speeds (overlap 0%, xRT):
#   Stock HTDemucs on LiteRT.js WebGPU (Vega 8) = 4.04 xRT (1925 ms / 7.78s chunk)
#   Voc_FT_5x on LiteRT.js WebGPU (Vega 8)      = 20.01 xRT (593 ms / 11.87s chunk)
HTD_LITERT_XRT = 4.04


def make_calibration_configs() -> list[tuple[str, HtdConfig]]:
    """22 diverse configs covering every pruning knob and interaction."""
    return [
        # 1. Baselines across dim_f
        ("base_1024", HtdConfig(dim_f=1024, chs=(48, 96, 192, 384), tpool=2, keep_layers=(0, 2, 4))),
        ("base_768", HtdConfig(dim_f=768, chs=(48, 96, 192, 384), tpool=2, keep_layers=(0, 2, 4))),
        ("base_1280", HtdConfig(dim_f=1280, chs=(48, 96, 192, 384), tpool=2, keep_layers=(0, 2, 4))),
        ("base_1536", HtdConfig(dim_f=1536, chs=(48, 96, 192, 384), tpool=2, keep_layers=(0, 2, 4))),
        # 2. DConv modes (live vs gn_fixed vs d1 vs d1_gn_fixed vs none vs mixed)
        ("dc_gnfix_all", HtdConfig(dim_f=1024, dconv_enc=("gn_fixed",)*4, dconv_dec=("gn_fixed",)*4)),
        ("dc_d1_all", HtdConfig(dim_f=1024, dconv_enc=("d1",)*4, dconv_dec=("d1",)*4)),
        ("dc_d1_gnfix", HtdConfig(dim_f=1024, dconv_enc=("d1_gn_fixed",)*4, dconv_dec=("d1_gn_fixed",)*4)),
        ("dc_none_all", HtdConfig(dim_f=1024, dconv_enc=("none",)*4, dconv_dec=("none",)*4)),
        ("dc_noL01", HtdConfig(dim_f=1024, dconv_enc=("none", "none", "full", "full"), dconv_dec=("none", "none", "full", "full"))),
        ("dc_gnfix_L01", HtdConfig(dim_f=1024, dconv_enc=("gn_fixed", "gn_fixed", "full", "full"), dconv_dec=("gn_fixed", "gn_fixed", "full", "full"))),
        # 3. Per-level channel pruning (isolating each level's cost)
        ("ch_c0_32", HtdConfig(dim_f=1024, chs=(32, 96, 192, 384))),
        ("ch_c1_64", HtdConfig(dim_f=1024, chs=(48, 64, 192, 384))),
        ("ch_c2_128", HtdConfig(dim_f=1024, chs=(48, 96, 128, 384))),
        ("ch_c3_256", HtdConfig(dim_f=1024, chs=(48, 96, 192, 256))),
        ("ch_32_64_128_256", HtdConfig(dim_f=1024, chs=(32, 64, 128, 256))),
        ("ch_16_64_128_256", HtdConfig(dim_f=1024, chs=(16, 64, 128, 256))),
        # 4. Bottleneck transformer knobs
        ("bot_5L", HtdConfig(dim_f=1024, keep_layers=(0, 1, 2, 3, 4))),
        ("bot_2L_tp4", HtdConfig(dim_f=1024, tpool=4, keep_layers=(0, 4))),
        ("bot_1L_tp4_d384_h2", HtdConfig(dim_f=1024, tpool=4, keep_layers=(0,), bot_dim=384, t_heads=6, t_hidden_scale=2.0)),
        ("bot_2L_tp4_d256_h2", HtdConfig(dim_f=1024, tpool=4, keep_layers=(0, 4), bot_dim=256, t_heads=4, t_hidden_scale=2.0)),
        ("bot_0L", HtdConfig(dim_f=1024, keep_layers=())),
        # 5. Ultra-fast multi-factor combo
        ("ultra_768_fast", HtdConfig(
            dim_f=768, chs=(32, 64, 128, 192),
            dconv_enc=("d1_gn_fixed", "d1_gn_fixed", "gn_fixed", "gn_fixed"),
            dconv_dec=("d1_gn_fixed", "d1_gn_fixed", "gn_fixed", "gn_fixed"),
            tpool=4, keep_layers=(0, 4), bot_dim=256, t_heads=4, t_hidden_scale=2.0,
        )),
    ]


FEATURE_NAMES = [
    "enc_conv_gflop",
    "enc_rw_gflop",
    "dec_rw_dir_gflop",
    "dec_rw_wino_gflop",
    "dec_convt_gflop",
    "dconv_live_gflop",
    "dconv_live_rows",
    "dconv_fix_gflop",
    "dconv_fix_mb",
    "bot_gemm_gflop",
    "bot_attn_gflop",
    "act_mb",
    "n_kernels",
]


def extract_features(cfg: HtdConfig) -> dict[str, float]:
    """Compute analytical per-op FLOPs, bytes, and dispatch counts for any HtdConfig."""
    F = cfg.dim_f
    T = cfg.dim_t
    chs = list(cfg.chs)
    enc_chs = list(cfg.enc_chs())
    dec_chs = list(cfg.dec_chs())
    in_chs = [4] + chs[:-1]

    enc_conv_f = 0.0
    enc_rw_f = 0.0
    dec_rw_dir_f = 0.0
    dec_rw_wino_f = 0.0
    dec_convt_f = 0.0
    dc_live_f = 0.0
    dc_live_rows = 0.0
    dc_fix_f = 0.0
    dc_fix_mb = 0.0
    act_elems = 4 * F * T * 2  # input + output
    n_kernels = 3  # in.stats, in.final, in.norm

    def add_dconv(Fr: int, C: int, mode: str):
        nonlocal dc_live_f, dc_live_rows, dc_fix_f, dc_fix_mb, act_elems, n_kernels
        if mode == "none":
            return
        depth = 1 if mode in ("d1", "d1_gn_fixed") else 2
        gn_fix = mode in ("gn_fixed", "d1_gn_fixed")
        Hd = max(4, C // cfg.dconv_comp)
        flops = depth * 2.0 * Fr * T * (Hd * C * 3 + 2 * C * Hd)
        if gn_fix:
            dc_fix_f += flops
            dc_fix_mb += depth * (Fr * (C + Hd) * T * 2 + Fr * C * T * 4) / 1e6
            n_kernels += 2 * depth
            act_elems += depth * Fr * Hd * T
        else:
            dc_live_f += flops
            dc_live_rows += depth * Fr * T / 1e3  # scaled in thousands of (row, t) positions
            n_kernels += 3 * depth
            act_elems += depth * Fr * (2 * Hd) * T

    # Encoder
    Fr = F
    for i in range(4):
        Fr //= 4
        Ci, Cm, Co = in_chs[i], enc_chs[i], chs[i]
        enc_conv_f += 2.0 * Cm * Ci * 8 * Fr * T
        enc_rw_f += 2.0 * (2 * Co) * Cm * Fr * T
        act_elems += Fr * (Cm + Co) * T
        n_kernels += 2
        add_dconv(Fr, Cm, cfg.dconv_enc[i])

    # Bottleneck
    bot_gemm_f = 0.0
    bot_attn_f = 0.0
    nL = len(cfg.keep_layers)
    if nL > 0:
        D = cfg.bot_dim
        Hf = int(round(D * cfg.t_hidden_scale / 64)) * 64
        Tp = T // cfg.tpool
        S = Tp * Fr
        Cb = chs[3]
        bot_gemm_f += 2.0 * S * D * Cb * 2  # up + down
        bot_gemm_f += nL * 2.0 * S * (D * 3 * D + D * D + D * Hf + Hf * D)
        bot_attn_f += nL * 4.0 * S * S * D
        act_elems += nL * (S * (4 * D + Hf))
        n_kernels += 2 + nL * 9

    # Decoder (j=0 is level 3, j=3 is level 0)
    for j in range(4):
        lvl = 3 - j
        Ci = chs[lvl]
        Cm = dec_chs[lvl]
        Co = in_chs[lvl] if j < 3 else 4
        rw_f = 2.0 * (2 * Cm) * Ci * 9 * Fr * T
        if Fr <= 16 and Ci == Cm:
            dec_rw_wino_f += rw_f
            n_kernels += 3
        else:
            dec_rw_dir_f += rw_f
            n_kernels += 1
        add_dconv(Fr, Cm, cfg.dconv_dec[lvl])
        dec_convt_f += 2.0 * Cm * Co * 8 * Fr * T
        act_elems += Fr * Cm * T + (4 * Fr * Co * T)
        n_kernels += 1
        Fr *= 4

    return {
        "enc_conv_gflop": enc_conv_f / 1e9,
        "enc_rw_gflop": enc_rw_f / 1e9,
        "dec_rw_dir_gflop": dec_rw_dir_f / 1e9,
        "dec_rw_wino_gflop": dec_rw_wino_f / 1e9,
        "dec_convt_gflop": dec_convt_f / 1e9,
        "dconv_live_gflop": dc_live_f / 1e9,
        "dconv_live_rows": dc_live_rows,
        "dconv_fix_gflop": dc_fix_f / 1e9,
        "dconv_fix_mb": dc_fix_mb,
        "bot_gemm_gflop": bot_gemm_f / 1e9,
        "bot_attn_gflop": bot_attn_f / 1e9,
        "act_mb": act_elems * 2.0 / 1e6,
        "n_kernels": float(n_kernels),
    }


def predict_t4_compiled_ms(cfg: HtdConfig) -> float:
    """Analytic Tesla T4 torch.compile FP16 roofline (calibrated to results/t4.md: HTDemucs=57.84ms, Voc_FT_5x=48.33ms).

    T4 specs: 65 TFLOP/s FP16 Tensor Core peak (~28 TFLOP/s effective on conv/GEMM), 320 GB/s HBM (~200 GB/s effective).
    Compiled CUDA Graphs eliminate Python launch overhead (~0.02 ms/kernel).
    """
    f = extract_features(cfg)
    # Compute-bound ops (GEMM, 3x3 conv, 8x1 conv, 1x1 conv) on T4 FP16 Tensor Cores (~22-30 TFLOP/s effective)
    t_conv_gemm = (
        (f["enc_conv_gflop"] + f["enc_rw_gflop"] + f["dec_rw_dir_gflop"] + f["dec_rw_wino_gflop"] + f["dec_convt_gflop"]) / 18.0
        + f["bot_gemm_gflop"] / 26.0
        + f["bot_attn_gflop"] / 14.0
        + (f["dconv_live_gflop"] + f["dconv_fix_gflop"]) / 8.0
    )
    # Memory-bandwidth-bound floor (200 GB/s = 200 MB/ms)
    # Live GroupNorm adds ~3x memory passes over DConv tensors; fixed GN folds into convs!
    mem_mb = f["act_mb"] * 2.2 + f["dconv_live_rows"] * 0.18 + f["dconv_fix_mb"] * 0.5
    t_mem = mem_mb / 180.0
    # STFT + iSTFT on T4 GPU (~2.2 ms for n_fft=4096) + CUDA Graph dispatch
    t_overhead = 2.2 + 0.025 * f["n_kernels"]
    return round(t_conv_gemm + 0.55 * t_mem + t_overhead, 2)


def params_m(cfg: HtdConfig) -> float:
    m = SpectralHTDemucsVoc(cfg)
    return round(sum(p.numel() for p in m.parameters()) / 1e6, 2)


# Timestamp-calibrated physical Vega 8 WebGPU op costs (ms/unit, from clean paired opt2_gpu.json timestamps * wall/prof)
GPU_PHYS_RATES = {
    "enc_conv_gflop": 3.85,
    "enc_rw_gflop": 3.45,
    "dec_rw_dir_gflop": 0.62,
    "dec_rw_wino_gflop": 0.99,
    "dec_convt_gflop": 1.65,
    "dconv_live_gflop": 5.50,
    "dconv_live_rows": 0.0195,
    "dconv_fix_gflop": 4.95,
    "bot_gemm_gflop": 2.25,
    "bot_attn_gflop": 4.90,
    "n_kernels": 0.12,
    "floor_ms": 8.5,
}


def predict_gpu_phys_ms(cfg: HtdConfig) -> float:
    f = extract_features(cfg)
    r = GPU_PHYS_RATES
    return float(
        r["floor_ms"]
        + f["enc_conv_gflop"] * r["enc_conv_gflop"]
        + f["enc_rw_gflop"] * r["enc_rw_gflop"]
        + f["dec_rw_dir_gflop"] * r["dec_rw_dir_gflop"]
        + f["dec_rw_wino_gflop"] * r["dec_rw_wino_gflop"]
        + f["dec_convt_gflop"] * r["dec_convt_gflop"]
        + f["dconv_live_gflop"] * r["dconv_live_gflop"]
        + f["dconv_live_rows"] * r["dconv_live_rows"]
        + f["dconv_fix_gflop"] * r["dconv_fix_gflop"]
        + f["bot_gemm_gflop"] * r["bot_gemm_gflop"]
        + f["bot_attn_gflop"] * r["bot_attn_gflop"]
        + f["n_kernels"] * r["n_kernels"]
    )


class SpeedOracle:
    def __init__(self, weights_path: str = MODEL_PATH):
        d = json.load(open(weights_path))
        self.feat_names = d["features"]
        self.w_gpu = np.array(d["gpu_nnls"]["w"], dtype=np.float64)
        self.w_cpu = np.array(d["cpu_nnls"]["w"], dtype=np.float64)
        self.meta = d

    def predict(self, cfg: HtdConfig) -> dict[str, float]:
        f = extract_features(cfg)
        x = np.array([f[k] for k in self.feat_names], dtype=np.float64)
        gpu_ms = predict_gpu_phys_ms(cfg)
        cpu_ms = float(max(20.0, x @ self.w_cpu))
        t4_ms = predict_t4_compiled_ms(cfg)
        gflop = (
            f["enc_conv_gflop"] + f["enc_rw_gflop"] + f["dec_rw_dir_gflop"]
            + f["dec_rw_wino_gflop"] + f["dec_convt_gflop"]
            + f["dconv_live_gflop"] + f["dconv_fix_gflop"]
            + f["bot_gemm_gflop"] + f["bot_attn_gflop"]
        )
        # End-to-end WebGPU includes ~28 ms WASM STFT+iSTFT+OLA overhead per 7.78s chunk (see W/htd-engine/NOTES.md)
        gpu_e2e_ms = gpu_ms + 28.0
        # Blended multi-device score (75% WebGPU core speed, 15% CPU WASM, 10% T4 compiled — per user guidance)
        return {
            "gpu_core_ms": round(gpu_ms, 2),
            "gpu_core_xrt": round(CHUNK_SEC * 1000.0 / gpu_ms, 2),
            "gpu_e2e_xrt": round(CHUNK_SEC * 1000.0 / gpu_e2e_ms, 2),
            "gpu_x_htd": round((CHUNK_SEC * 1000.0 / gpu_e2e_ms) / HTD_LITERT_XRT, 2),
            "cpu_ort_ms": round(cpu_ms, 1),
            "cpu_ort_xrt": round(CHUNK_SEC * 1000.0 / cpu_ms, 2),
            "cpu_wasm_xrt": round(CHUNK_SEC * 1000.0 / (cpu_ms / 3.5), 2),
            "t4_ms": t4_ms,
            "t4_xrt": round(CHUNK_SEC * 1000.0 / t4_ms, 1),
            "gflop": round(gflop, 2),
        }


def run_sweep():
    import onnxruntime as ort
    import torch

    os.makedirs(SWEEP_DIR, exist_ok=True)
    cfgs = make_calibration_configs()
    print(f"Exporting and CPU-timing {len(cfgs)} calibration configs...", flush=True)

    cpu_results = {}
    gpu_jobs = [
        # Throwaway warmup first so GPU clocks are fully ramped
        {"url": "/models/sweep/base_1024.onnx", "warm": 2, "reps": 1, "profile": False}
    ]
    for name, cfg in cfgs:
        onnx_path = os.path.join(SWEEP_DIR, f"{name}.onnx")
        if not os.path.exists(onnx_path):
            torch.manual_seed(0)
            m = SpectralHTDemucsVoc(cfg).eval()
            export_onnx(m, onnx_path, fold_gn=True)
        # ORT CPU 4-thread timing (1 warmup + 2 reps, min)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
        inp = np.zeros((1, 4, cfg.dim_f, cfg.dim_t), dtype=np.float32)
        sess.run(["output"], {"input": inp})
        ts = []
        for _ in range(2):
            t0 = time.perf_counter()
            sess.run(["output"], {"input": inp})
            ts.append((time.perf_counter() - t0) * 1000.0)
        cpu_ms = min(ts)
        cpu_results[name] = round(cpu_ms, 1)
        print(f"  [CPU] {name:24s} {cpu_ms:7.1f} ms ({CHUNK_SEC*1000/cpu_ms:5.2f} xRT)", flush=True)
        gpu_jobs.append({"url": f"/models/sweep/{name}.onnx", "warm": 2, "reps": 5, "profile": False})

    # Run WebGPU benchmark in batches of 8 to keep Chromium VRAM/RAM well under watchdog limit
    gpu_results = {}
    batch_size = 8
    names = [n for n, _ in cfgs]
    for b0 in range(0, len(names), batch_size):
        b_names = names[b0 : b0 + batch_size]
        b_jobs = [gpu_jobs[0]] + gpu_jobs[1 + b0 : 1 + b0 + batch_size]
        jf = os.path.join(ROOT, "bench", f"sweep_b{b0}.json")
        json.dump(b_jobs, open(jf, "w"))
        print(f"Running WebGPU batch {b0}..{b0+len(b_names)-1}...", flush=True)
        proc = subprocess.run(
            ["node", os.path.join(ROOT, "bench", "bench_gpu.mjs"), jf],
            capture_output=True, text=True, check=True,
        )
        out = json.loads(proc.stdout)
        for nm, r in zip(b_names, out[1:]):
            if "error" in r:
                print(f"  [GPU ERROR] {nm}: {r['error']}")
            else:
                gpu_results[nm] = r
                print(f"  [GPU] {nm:24s} {r['msMedian']:6.1f} ms med ({r['msMin']:5.1f} min) = {r['xrt']:6.2f} xRT | {r['flops']:5.1f} GF", flush=True)

    rows = []
    for name, cfg in cfgs:
        if name not in gpu_results:
            continue
        rows.append({
            "name": name,
            "cfg": cfg.to_dict(),
            "features": extract_features(cfg),
            "gpu_ms": gpu_results[name]["msMedian"],
            "gpu_min_ms": gpu_results[name]["msMin"],
            "gpu_xrt": gpu_results[name]["xrt"],
            "gpu_mib": gpu_results[name]["gpuMiB"],
            "cpu_ms": cpu_results[name],
            "t4_ms": predict_t4_compiled_ms(cfg),
        })
    json.dump(rows, open(RESULTS_PATH, "w"), indent=2)
    print(f"Saved {len(rows)} sweep measurements to {RESULTS_PATH}")
    fit_oracle()


def fit_nnls_loo(X: np.ndarray, y: np.ndarray, ridge: float = 1e-3):
    # Scale columns to unit norm for numerical stability, add tiny ridge
    scales = np.maximum(X.std(axis=0), 1e-6)
    Xs = X / scales
    n, p = Xs.shape
    A = np.vstack([Xs, np.sqrt(ridge) * np.eye(p)])
    b = np.concatenate([y, np.zeros(p)])
    ws, _ = nnls(A, b)
    w = ws / scales
    pred = X @ w
    rel_err = (pred - y) / y
    rms = float(np.sqrt(np.mean(rel_err**2)))

    # Leave-one-out CV
    loo_errs = []
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        Ai = np.vstack([Xs[mask], np.sqrt(ridge) * np.eye(p)])
        bi = np.concatenate([y[mask], np.zeros(p)])
        wsi, _ = nnls(Ai, bi)
        pi = float(Xs[i] @ wsi)
        loo_errs.append((pi - y[i]) / y[i])
    loo_rms = float(np.sqrt(np.mean(np.array(loo_errs) ** 2)))
    return w, pred, rms, loo_rms, loo_errs


def fit_oracle():
    rows = json.load(open(RESULTS_PATH))
    X = np.array([[r["features"][k] for k in FEATURE_NAMES] for r in rows], dtype=np.float64)
    y_gpu = np.array([r["gpu_ms"] for r in rows], dtype=np.float64)
    y_cpu = np.array([r["cpu_ms"] for r in rows], dtype=np.float64)

    w_gpu, p_gpu, rms_gpu, loo_gpu, loo_e_gpu = fit_nnls_loo(X, y_gpu, ridge=1e-2)
    w_cpu, p_cpu, rms_cpu, loo_cpu, loo_e_cpu = fit_nnls_loo(X, y_cpu, ridge=1e-2)

    print(f"\n=== WebGPU NNLS Speed Oracle (n={len(rows)}) ===")
    print(f"  Train RMS: {rms_gpu*100:.2f}% | Leave-One-Out RMS: {loo_gpu*100:.2f}%")
    for k, val in zip(FEATURE_NAMES, w_gpu):
        if val > 1e-4:
            print(f"    {k:20s}: {val:.4f} ms/unit")

    print(f"\n=== CPU ORT NNLS Speed Oracle (n={len(rows)}) ===")
    print(f"  Train RMS: {rms_cpu*100:.2f}% | Leave-One-Out RMS: {loo_cpu*100:.2f}%")

    print("\nPer-config fit check (WebGPU):")
    for r, pg, eg in zip(rows, p_gpu, loo_e_gpu):
        print(f"  {r['name']:22s} meas={r['gpu_ms']:6.1f} ms  pred={pg:6.1f} ms  LOO={eg*100:+5.1f}%  | CPU={r['cpu_ms']:6.0f} ms | T4={r['t4_ms']:5.1f} ms")

    out = {
        "n": len(rows),
        "features": FEATURE_NAMES,
        "gpu_nnls": {"w": w_gpu.tolist(), "train_rms": rms_gpu, "loo_rms": loo_gpu},
        "cpu_nnls": {"w": w_cpu.tolist(), "train_rms": rms_cpu, "loo_rms": loo_cpu},
    }
    json.dump(out, open(MODEL_PATH, "w"), indent=2)
    print(f"Saved speed oracle to {MODEL_PATH}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--fit", action="store_true")
    a = ap.parse_args()
    if a.sweep:
        run_sweep()
    elif a.fit:
        fit_oracle()
    else:
        print("Specify --sweep or --fit")
