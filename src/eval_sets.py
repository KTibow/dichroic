"""Evaluate any Voc_FT ONNX model on musdb30, cc30, and splice30 (overlap=1.0).

Supports both GPU (PyTorch via onnx2torch, ~15 s per model on MI355X) and CPU (ONNX Runtime).

Usage:
    python src/eval_sets.py --onnx runs/3x_G2_K2048/core.onnx --eval_dir data/sets --backend gpu --out results/eval.jsonl
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vocft_core import demix, sdr  # noqa: E402


def make_runner_gpu(onnx_path: str, fp32: bool = True):
    import torch
    from vocft_core import VocFtOnnxWrapper

    dev = "cuda"
    model = VocFtOnnxWrapper(onnx_path).to(dev).eval()

    def run_all(parts):
        outs = []
        with torch.no_grad():
            for j in range(0, len(parts), 4):
                batch = torch.from_numpy(np.stack(parts[j : j + 4])).to(dev)
                if fp32:
                    y = model(batch)
                else:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        y = model(batch)
                outs.extend(list(y.float().cpu().numpy()))
        return outs

    return model.chunk, run_all


def make_runner_ort(onnx_path: str, threads: int = 4):
    import onnx
    import onnxruntime as ort
    from scipy.signal import istft, stft

    m = onnx.load(onnx_path, load_external_data=False)
    dims = m.graph.input[0].type.tensor_type.shape.dim
    dim_f = int(dims[2].dim_value)
    dim_t = int(dims[3].dim_value)
    n_fft, hop, compensate = 7680, 1024, 1.021
    chunk = hop * (dim_t - 1)
    nbins = n_fft // 2 + 1

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_path, sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    win = np.hanning(n_fft + 1)[:-1].astype(np.float32)

    def run_all(parts):
        outs = []
        for p in parts:
            # Matches torch.stft(center=True, window=hann(periodic=True))
            pad = n_fft // 2
            xp = np.pad(p, ((0, 0), (pad, pad)), mode="reflect")
            _, _, Z = stft(xp, nperseg=n_fft, noverlap=n_fft - hop, window=win, boundary=None, padded=False)
            Z = Z[:, :dim_f, :dim_t] * (win.sum() / 1.0)
            spec = np.stack([Z.real, Z.imag], axis=1).reshape(1, 4, dim_f, dim_t).astype(np.float32)
            y = sess.run([out_name], {in_name: spec})[0][0].reshape(2, 2, dim_f, dim_t)
            C = y[:, 0] + 1j * y[:, 1]
            if dim_f < nbins:
                C = np.pad(C, ((0, 0), (0, nbins - dim_f), (0, 0)))
            _, w = istft(C / win.sum(), nperseg=n_fft, noverlap=n_fft - hop, window=win, boundary=False)
            w = w[:, pad : pad + p.shape[-1]] * compensate
            outs.append(w.astype(np.float32))
        return outs

    return chunk, run_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--name", default="")
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--sets", default="musdb30,cc30,splice30")
    ap.add_argument("--backend", choices=["gpu", "ort"], default="gpu")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--overlap", type=float, default=1.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    t0 = time.time()
    chunk, run_all = make_runner_gpu(a.onnx) if a.backend == "gpu" else make_runner_ort(a.onnx, a.threads)
    rec = {"name": a.name or os.path.basename(os.path.dirname(a.onnx)), "onnx": a.onnx, "backend": a.backend, "overlap": a.overlap}

    for s in a.sets.split(","):
        s = s.strip()
        sp = os.path.join(a.eval_dir, s)
        if not os.path.isdir(sp):
            continue
        vals = []
        for c in sorted(os.listdir(sp)):
            mp, vp = os.path.join(sp, c, "mixture.flac"), os.path.join(sp, c, "vocals.flac")
            if not (os.path.exists(mp) and os.path.exists(vp)):
                continue
            x, _ = sf.read(mp, dtype="float32", always_2d=True)
            y, _ = sf.read(vp, dtype="float32", always_2d=True)
            vals.append(sdr(y.T, demix(np.ascontiguousarray(x.T), chunk, a.overlap, run_all)))
        rec[s] = round(float(np.mean(vals)), 3)
        rec[s + "_n"] = len(vals)

    if "musdb30" in rec and "cc30" in rec:
        rec["pub"] = round((rec["musdb30"] + rec["cc30"]) / 2.0, 3)
    if all(k in rec for k in ("musdb30", "cc30", "splice30")):
        rec["Q3"] = round((rec["musdb30"] + rec["cc30"] + rec["splice30"]) / 3.0, 3)
    rec["sec"] = round(time.time() - t0, 1)

    line = json.dumps(rec)
    print(line, flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "a") as f:
            f.write(line + "\n")


if __name__ == "__main__":
    main()
