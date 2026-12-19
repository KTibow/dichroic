"""Export trained HTD v2 checkpoints to deployment LiteRT (.tflite), fp32 ONNX, and fp16 ONNX via src/htd_export.py,
then check exact numerical parity (max_abs_diff, mean_abs_diff, SNR dB) between PyTorch and the exported .tflite
(plus fp32/fp16 ONNX) on a real audio spectrogram chunk.

Runs each export and parity check in an isolated subprocess to keep RAM well below host limits (<2.5 GB).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = "/home/kendell/Code/dichroic"
CALIB_WAV = os.path.join(ROOT, "data/musdb/BKS_-_Bulldozer/mixture.flac")
CHECK_WAV = os.path.join(ROOT, "data/musdb/AM_Contra_-_Heart_Peripheral/mixture.flac")
EXPORTS_DIR = os.path.join(ROOT, "results", "htd_v2", "exports")
OUT_JSONL = os.path.join(ROOT, "results", "htd_v2", "exports_parity.jsonl")


def avail_mb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def wait_mem(min_mb: float = 2200.0):
    while avail_mb() < min_mb:
        print(f"[MEM] Waiting for >= {min_mb:.0f} MB available (now {avail_mb():.0f} MB)...", flush=True)
        time.sleep(10)


PARITY_HELPER = r"""
import json, math, os, sys
import numpy as np
import onnxruntime as ort
import soundfile as sf
import torch
from ai_edge_litert.interpreter import Interpreter

ROOT = sys.argv[1]
PT_PATH = sys.argv[2]
EXP_DIR = sys.argv[3]
CHECK_WAV = sys.argv[4]

sys.path.insert(0, ROOT)
from htd.arch import HtdConfig, SpectralHTDemucsVoc

ck = torch.load(PT_PATH, map_location="cpu", weights_only=False)
cfg = HtdConfig.from_dict(ck["cfg"])
m = SpectralHTDemucsVoc(cfg).eval()
m.load_state_dict(ck.get("ema", ck.get("model", ck)), strict=True)
params_m = round(sum(p.numel() for p in m.parameters()) / 1e6, 3)

# Loudest 7.78s chunk of CHECK_WAV
wav = sf.read(CHECK_WAV, dtype="float32", always_2d=True)[0].T.copy()
chunk = 343040
starts = range(0, wav.shape[1] - chunk + 1, chunk)
s = max(starts, key=lambda s0: float((wav[:, s0:s0 + chunk] ** 2).mean()))
z = torch.stft(torch.from_numpy(wav[:, s:s + chunk]), 4096, 1024, window=torch.hann_window(4096), center=True, return_complex=True)[:, :m.dim_f]
x_np = torch.stack([z.real, z.imag], 1).reshape(1, 4, m.dim_f, -1).numpy().astype(np.float32)

with torch.no_grad():
    y_pt = m.core(torch.from_numpy(x_np)).numpy().astype(np.float32)

# Also check PyTorch after fold_all_fixed_gn_()
m.fold_all_fixed_gn_()
with torch.no_grad():
    y_pt_fold = m.core(torch.from_numpy(x_np)).numpy().astype(np.float32)

def stats(ref, got):
    diff = np.abs(ref - got)
    max_abs = float(diff.max())
    mean_abs = float(diff.mean())
    num = float(np.sum(ref.astype(np.float64) ** 2))
    den = float(np.sum((ref.astype(np.float64) - got.astype(np.float64)) ** 2))
    snr = round(10.0 * math.log10(num / max(den, 1e-30)), 2)
    return {"max_abs_diff": float(f"{max_abs:.6g}"), "mean_abs_diff": float(f"{mean_abs:.6g}"), "snr_db": snr}

res = {
    "dim_f": int(m.dim_f),
    "params_m": params_m,
    "pt_output_amax": round(float(np.abs(y_pt).max()), 4),
    "pt_fold_vs_pt": stats(y_pt, y_pt_fold),
}

# ORT fp32 & fp16
for tag, fn in (("onnx_fp32", "model.onnx"), ("onnx_fp16", "model_fp16.onnx")):
    p = os.path.join(EXP_DIR, fn)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 4
    sess = ort.InferenceSession(p, sess_options=so, providers=["CPUExecutionProvider"])
    y = sess.run(None, {"input": x_np})[0].astype(np.float32)
    del sess
    res[f"{tag}_vs_pt"] = stats(y_pt, y)

# LiteRT (.tflite) via ai_edge_litert
tfl_path = os.path.join(EXP_DIR, "model.tflite")
interp = Interpreter(model_path=tfl_path, num_threads=4)
interp.allocate_tensors()
idet = interp.get_input_details()[0]
odet = interp.get_output_details()[0]
ishape = list(idet["shape"])
oshape = list(odet["shape"])
x_in = np.transpose(x_np, (0, 2, 3, 1)).copy() if (ishape[3] == 4 and ishape[1] != 4) else x_np
interp.set_tensor(idet["index"], x_in)
interp.invoke()
y_tfl = interp.get_tensor(odet["index"]).astype(np.float32)
if oshape[3] == 4 and oshape[1] != 4:
    y_tfl = np.transpose(y_tfl, (0, 3, 1, 2)).copy()
res["tflite_vs_pt"] = stats(y_pt, y_tfl)
res["tflite_ishape"] = [int(v) for v in ishape]
res["tflite_oshape"] = [int(v) for v in oshape]
res["sizes_mb"] = {
    "tflite": round(os.path.getsize(tfl_path) / 1e6, 2),
    "onnx_fp16": round(os.path.getsize(os.path.join(EXP_DIR, "model_fp16.onnx")) / 1e6, 2),
    "onnx_fp32": round(os.path.getsize(os.path.join(EXP_DIR, "model.onnx")) / 1e6, 2),
    "pt_ema": round(os.path.getsize(PT_PATH) / 1e6, 2),
}
print("PARITY_JSON:" + json.dumps(res))
"""


def export_one(name: str, pt_path: str, force: bool = False) -> dict:
    exp_dir = os.path.join(EXPORTS_DIR, name)
    os.makedirs(exp_dir, exist_ok=True)
    tfl_p = os.path.join(exp_dir, "model.tflite")
    onnx_p = os.path.join(exp_dir, "model.onnx")
    ref_prefix = os.path.join(exp_dir, "ref")

    if force or not (os.path.exists(tfl_p) and os.path.exists(onnx_p)):
        wait_mem(2200.0)
        print(f"[EXPORT] {name} from {pt_path} (MemAvail={avail_mb():.0f} MB)...", flush=True)
        subprocess.run(
            [sys.executable, os.path.join(ROOT, "src", "htd_export.py"), pt_path, name, exp_dir, "--pt", "--calib", CALIB_WAV, "--check", CHECK_WAV],
            cwd=ROOT, check=True,
        )
    else:
        print(f"[EXPORT] {name} already exported, checking parity...", flush=True)

    if force or not (os.path.exists(ref_prefix + ".in.f32") and os.path.exists(ref_prefix + ".out.f32")):
        subprocess.run(
            [sys.executable, os.path.join(ROOT, "bench", "make_ref.py"), onnx_p, CHECK_WAV, ref_prefix],
            cwd=ROOT, check=True,
        )

    wait_mem(2000.0)
    proc = subprocess.run(
        [sys.executable, "-c", PARITY_HELPER, ROOT, pt_path, exp_dir, CHECK_WAV],
        cwd=ROOT, capture_output=True, text=True, check=True,
    )
    line = next(l for l in proc.stdout.splitlines() if l.startswith("PARITY_JSON:"))
    res = json.loads(line.split("PARITY_JSON:", 1)[1])
    res["name"] = name
    res["pt_path"] = os.path.relpath(pt_path, ROOT)
    res["export_dir"] = os.path.relpath(exp_dir, ROOT)
    res["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    print(
        f"[PARITY] {name:18s} | tflite vs PT: max_abs={res['tflite_vs_pt']['max_abs_diff']:.3e}, snr={res['tflite_vs_pt']['snr_db']:.1f} dB "
        f"| fp16_onnx snr={res['onnx_fp16_vs_pt']['snr_db']:.1f} dB | sizes(MB): tflite={res['sizes_mb']['tflite']}, fp16={res['sizes_mb']['onnx_fp16']}",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="+", help="name:path_to_final_ema.pt")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=OUT_JSONL)
    a = ap.parse_args()

    existing = {}
    if os.path.exists(a.out):
        with open(a.out) as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    existing[r["name"]] = r

    for item in a.items:
        name, pt_path = item.split(":", 1)
        if not os.path.isabs(pt_path):
            pt_path = os.path.join(ROOT, pt_path)
        res = export_one(name, pt_path, force=a.force)
        existing[name] = res
        with open(a.out, "w") as f:
            for k in sorted(existing):
                f.write(json.dumps(existing[k]) + "\n")


if __name__ == "__main__":
    main()
