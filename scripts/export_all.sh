#!/bin/bash
# Export all Pareto frontier winners + 1x Voc_FT to static fp32 ONNX, fp16 ONNX, and LiteRT ntc .tflite.
# Runs sequentially under nice/ionice to stay well within minibot's 7 GB RAM.
set -euo pipefail

ROOT=/home/kendell/Code/dichroic
TEACHER=/home/kendell/Code/lyrics-frontier/vocal-frontier/work/tmp/vocft_src/vocft_t512.onnx
UV="uv run --no-project"
CAP=/home/kendell/Code/lyrics-frontier/vocal-frontier/work/engine-forms/tools/capped.sh

export_one() {
  local name=$1
  local src=$2
  local out="$ROOT/dist/$name"
  mkdir -p "$out"
  echo "=== Exporting $name ==="
  # 1. Static simplified fp32 ONNX + fp16 ONNX
  nice -n 19 ionice -c3 "$CAP" 2500M $UV \
    --with onnx --with onnxsim --with onnxconverter-common --with numpy \
    python "$ROOT/src/export_litert.py" --onnx "$src" --out_dir "$out" --skip_tflite --skip_parity

  # 2. LiteRT .tflite via onnx2tf 2.6.9 + tfltdf.py ntc
  local td="$out/_tfl_tmp"
  rm -rf "$td"
  nice -n 19 ionice -c3 "$CAP" 2500M timeout 600 $UV \
    --with onnx2tf==2.6.9 --with onnx --with numpy \
    onnx2tf -i "$out/model.onnx" -o "$td" > "$out/onnx2tf.log" 2>&1
  $UV --with flatbuffers --with numpy \
    python "$ROOT/src/tfltdf.py" "$td" "$td/model_float32.tflite" "$out/model.tflite" ntc
  rm -rf "$td" "$out/onnx2tf.log"
  ls -lh "$out/model.onnx" "$out/model_fp16.onnx" "$out/model.tflite"
}

export_one Voc_FT_litert        "$TEACHER"
export_one Voc_FT_2x            "$ROOT/runs/2x_p100_K2048/core.onnx"
export_one Voc_FT_3x_h48        "$ROOT/runs/3x_G2_K2048_h48/core.onnx"
export_one Voc_FT_3x_h96        "$ROOT/runs/3x_G2_K2048/core.onnx"
export_one Voc_FT_4x            "$ROOT/runs/4x_K2048_d32_noL0TDF/core.onnx"
export_one Voc_FT_4x_8k         "$ROOT/runs/4x_G2_K1536/core.onnx"
export_one Voc_FT_5x            "$ROOT/runs/5x_K1536_e16_noL0TDF/core.onnx"

echo "ALL_EXPORTS_DONE"
