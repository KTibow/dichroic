"""Parity check for src/htd_student.py: from_onnx(<deployment ONNX>, name).core against onnxruntime on the same file.

    .venv-htd/bin/python src/test_htd_student.py [names...] [--raw]

Input: the loudest 343040-sample chunk of data/musdb/AM_Contra_-_Heart_Peripheral/mixture.flac, STFT'd as the student
does. fp32: the PyTorch core rebuilt from
model.onnx vs ORT on model.onnx. fp16: the core rebuilt from model_fp16.onnx (weights upcast) vs ORT on model_fp16.onnx,
which also runs its activations in fp16, so expect far less there. For the v2 exports, "ref" compares against their
ref.out.f32 for ref.in.f32 (raw [1, 4, dim_f, 336] float32; ref.in is that same loudest chunk). --raw also checks the raw training exports
(htd/results/s2_runs/runs/<name>/core.onnx) still load, and that they give the same weights as the deployment file.
"""
import gc
import math
import os
import sys

import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from htd_student import STUDENTS, from_onnx  # noqa: E402

PUBLISHED = ["HTD_16k_HQ", "HTD_11k_HQ", "HTD_11k_Fast_v1", "HTD_8k_Fast", "HTD_8k_d1"]  # the first series
TRAINED_AS = {"HTD_11k_Fast_v1": "HTD_11k_Fast"}  # its folder names in dist/ and htd/results/s2_runs/runs/
V2 = ["HTD_16k_Full", "HTD_16k_GN", "HTD_16k_Fast_GN", "HTD_11k_Full", "HTD_11k_GN", "HTD_11k_Fast_GN",
      "HTD_11k_Fast_gn_all", "HTD_8k_ASR_GN", "HTD_8k_ASR_gn_all"]
torch.set_num_threads(2)


def export_dir(name):
    return os.path.join(ROOT, "dist" if name in PUBLISHED else "results/htd_v2/exports", TRAINED_AS.get(name, name))


def loud_chunk():
    wav = sf.read(os.path.join(ROOT, "data/musdb/AM_Contra_-_Heart_Peripheral/mixture.flac"), dtype="float32", always_2d=True)[0].T
    n = 343040; s = max(range(0, wav.shape[1] - n + 1, n), key=lambda s: float((wav[:, s:s + n] ** 2).mean()))
    z = torch.stft(torch.from_numpy(wav[:, s:s + n].copy()), 4096, 1024, window=torch.hann_window(4096), center=True, return_complex=True)
    return z  # [2, 2049, 336]


def ort_run(path, x):
    o = ort.SessionOptions(); o.intra_op_num_threads = 2; o.inter_op_num_threads = 1
    sess = ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])
    y = sess.run(None, {sess.get_inputs()[0].name: x})[0]; del sess
    return y


def cmp(want, got):
    err = got.astype(np.float64) - want
    snr = 10 * math.log10((want.astype(np.float64) ** 2).sum() / max((err ** 2).sum(), 1e-300))
    return float(np.abs(err).max()), float(np.abs(want).max()), snr


def check(name, z, raw):
    d, rows = export_dir(name), []
    f = STUDENTS[name]["dim_f"]
    ins = [("mix", torch.stack([z.real, z.imag], 1)[:, :, :f].reshape(1, 4, f, -1).numpy())]
    for prec, fn in (("fp32", "model.onnx"), ("fp16", "model_fp16.onnx")):
        p = os.path.join(d, fn); m = from_onnx(p, name)
        if prec == "fp32": sd32 = {k: v.clone() for k, v in m.state_dict().items()}
        for tag, x in ins:
            with torch.no_grad(): got = m.core(torch.from_numpy(x)).numpy()
            want = ort_run(p, x)
            rows.append((name, prec, tag) + cmp(want, got))
        if prec == "fp32" and os.path.exists(os.path.join(d, "ref.in.f32")):  # v2 exports ship an input/output pair
            x = np.fromfile(os.path.join(d, "ref.in.f32"), np.float32).reshape(1, 4, f, 336)
            with torch.no_grad(): got = m.core(torch.from_numpy(x)).numpy()
            rows.append((name, "fp32", "ref") + cmp(np.fromfile(os.path.join(d, "ref.out.f32"), np.float32).reshape(got.shape), got))
        del m; gc.collect()
    p = os.path.join(ROOT, "htd/results/s2_runs/runs", TRAINED_AS.get(name, name), "core.onnx")
    if raw and os.path.exists(p):
        m = from_onnx(p, name); x = ins[0][1]
        with torch.no_grad(): got = m.core(torch.from_numpy(x)).numpy()
        rows.append((name, "raw", "mix") + cmp(ort_run(p, x), got))
        dw = max(float((m.state_dict()[k] - sd32[k]).abs().max()) for k in sd32)
        print(f"  {name}: raw vs deployment weights, max abs diff {dw:.2e}")
        del m; gc.collect()
    return rows


if __name__ == "__main__":
    raw = "--raw" in sys.argv
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or PUBLISHED + V2
    z = loud_chunk()
    print(f"{'model':22} {'check':7} {'input':6} {'max|diff|':>10} {'max|ref|':>9} {'SNR dB':>7}", flush=True)
    for n in names:
        for r in check(n, z, raw):
            print(f"{r[0]:22} {r[1]:7} {r[2]:6} {r[3]:10.2e} {r[4]:9.1f} {r[5]:7.1f}", flush=True)
