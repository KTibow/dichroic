"""Export trained Voc_FT ONNX cores to:
  1. Static simplified fp32 ONNX (`model.onnx`)
  2. Verified fp16 ONNX (`model_fp16.onnx`, half download size)
  3. LiteRT `.tflite` (`model.tflite`, via onnx2tf + ntc TDF rewrite for WebGPU ML Drift)

Usage:
    python src/export_litert.py --onnx runs/3x_G2_K2048/core.onnx --out_dir dist/Voc_FT_3x
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import onnx


def make_static_onnx(src: str, dst: str) -> int:
    """Fix input shape to [1, 4, K, 512], simplify, and return K."""
    import onnxsim

    m = onnx.load(src)
    K = int(m.graph.input[0].type.tensor_type.shape.dim[2].dim_value)
    for inp in m.graph.input:
        dims = inp.type.tensor_type.shape.dim
        dims[0].dim_value = 1
        dims[1].dim_value = 4
        dims[2].dim_value = K
        dims[3].dim_value = 512
    ms, ok = onnxsim.simplify(m)
    assert ok, "onnxsim failed"
    onnx.save(ms, dst)
    return K


def make_fp16_onnx(src_fp32: str, dst_fp16: str):
    """Convert static fp32 ONNX to fp16 weights/compute (keeping I/O fp32 for drop-in use)."""
    import warnings
    from onnxconverter_common import float16

    m = onnx.load(src_fp32)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m16 = float16.convert_float_to_float16(m, keep_io_types=True)
    onnx.save(m16, dst_fp16)


def make_litert_ntc(src_static_onnx: str, dst_tflite: str):
    """Convert static ONNX -> TFLite via onnx2tf 2.6.9 -> ntc TDF rewrite (src/tfltdf.py)."""
    src_dir = os.path.dirname(os.path.abspath(__file__))
    tfltdf = os.path.join(src_dir, "tfltdf.py")
    with tempfile.TemporaryDirectory(prefix="dichroic_tfl_") as td:
        subprocess.run(
            ["onnx2tf", "-i", src_static_onnx, "-o", td, "-osd"],
            check=True,
        )
        base = os.path.splitext(os.path.basename(src_static_onnx))[0]
        raw_tfl = os.path.join(td, f"{base}_float32.tflite")
        if not os.path.exists(raw_tfl):
            cands = [f for f in os.listdir(td) if f.endswith("_float32.tflite")]
            assert cands, f"no float32 tflite found in {td}: {os.listdir(td)}"
            raw_tfl = os.path.join(td, cands[0])
        subprocess.run(
            [sys.executable, tfltdf, td, raw_tfl, dst_tflite, "ntc"],
            check=True,
        )


def verify_fp16_parity(fp32_onnx: str, fp16_onnx: str, K: int) -> float:
    import gc
    import onnxruntime as ort

    rng = np.random.default_rng(0)
    x = (rng.standard_normal((1, 4, K, 512)).astype(np.float32)) * 0.1
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    s32 = ort.InferenceSession(fp32_onnx, sess_options=opts, providers=["CPUExecutionProvider"])
    y32 = s32.run(None, {s32.get_inputs()[0].name: x})[0]
    del s32
    gc.collect()
    s16 = ort.InferenceSession(fp16_onnx, sess_options=opts, providers=["CPUExecutionProvider"])
    y16 = s16.run(None, {s16.get_inputs()[0].name: x})[0]
    del s16
    gc.collect()
    snr = 10 * np.log10(np.sum(y32 ** 2) / max(np.sum((y32 - y16) ** 2), 1e-12))
    return float(snr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--skip_tflite", action="store_true")
    ap.add_argument("--skip_fp16", action="store_true")
    ap.add_argument("--skip_parity", action="store_true")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    fp32_p = os.path.join(a.out_dir, "model.onnx")
    K = make_static_onnx(a.onnx, fp32_p)
    print(f"[export] static fp32 ONNX (K={K}): {fp32_p} ({os.path.getsize(fp32_p)/1e6:.1f} MB)")

    if not a.skip_fp16:
        fp16_p = os.path.join(a.out_dir, "model_fp16.onnx")
        make_fp16_onnx(fp32_p, fp16_p)
        if not a.skip_parity:
            snr = verify_fp16_parity(fp32_p, fp16_p, K)
            print(f"[export] fp16 ONNX: {fp16_p} ({os.path.getsize(fp16_p)/1e6:.1f} MB, random-input SNR={snr:.1f} dB)")
        else:
            print(f"[export] fp16 ONNX: {fp16_p} ({os.path.getsize(fp16_p)/1e6:.1f} MB)")

    if not a.skip_tflite:
        tfl_p = os.path.join(a.out_dir, "model.tflite")
        make_litert_ntc(fp32_p, tfl_p)
        print(f"[export] LiteRT ntc TFLite: {tfl_p} ({os.path.getsize(tfl_p)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
