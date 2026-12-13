#!/bin/bash
# Unified minibot WebGPU (LiteRT.js fp16) speed & numerical SNR benchmark for all trained Dichroic models vs HTDemucs.
set -euo pipefail

ROOT=/home/kendell/Code/dichroic
D=/home/kendell/Code/lyrics-frontier/vocal-frontier/work/engine-forms
F=$D/frameworks
L=/home/kendell/Code/lyrics-frontier/vocal-frontier/work/claude/latency
UV="uv run --no-project"
CAP=$D/tools/capped.sh

ln -sfn "$ROOT/dist" "$F/tfl/dichroic"

prep_job() {
  local name=$1
  local K=$2
  local ref_in=$3
  local onnx="$ROOT/dist/$name/model.onnx"
  ln -sf "$ref_in.in.f32" "$D/ref/dich_$name.in.f32"
  nice -n 19 ionice -c3 "$CAP" 2500M $UV --with onnxruntime --with numpy \
    python "$D/tools/mkref.py" "$onnx" "$D/ref/dich_$name.in.f32" "$D/ref/dich_$name.out.f32"
  echo "[{\"engine\": \"ext\", \"module\": \"/frameworks/litert/run.js\", \"name\": \"dich_$name\", \"tflite\": \"tfl/dichroic/$name/model.tflite\", \"accelerator\": \"webgpu\", \"precision\": \"fp16\", \"dims\": [1, 4, $K, 512], \"ref\": \"dich_$name\", \"reps\": 5, \"warm\": 2, \"timeoutMs\": 600000}]" > "$L/jobs/cb_dich_$name.json"
}

echo "== Generating ORT fp32 reference outputs =="
# Voc_FT_litert is the exact vocft_t512 graph; reuse existing ref/vocft.{in,out}.f32 (avoids 2.5G ORT peak on K=3072)
ln -sf vocft.in.f32 "$D/ref/dich_Voc_FT_litert.in.f32"
ln -sf vocft.out.f32 "$D/ref/dich_Voc_FT_litert.out.f32"
echo '[{"engine": "ext", "module": "/frameworks/litert/run.js", "name": "dich_Voc_FT_litert", "tflite": "tfl/dichroic/Voc_FT_litert/model.tflite", "accelerator": "webgpu", "precision": "fp16", "dims": [1, 4, 3072, 512], "ref": "dich_Voc_FT_litert", "reps": 5, "warm": 2, "timeoutMs": 600000}]' > "$L/jobs/cb_dich_Voc_FT_litert.json"
prep_job Voc_FT_2x      2048 p100
prep_job Voc_FT_3x_h48  2048 p100
prep_job Voc_FT_3x_h96  2048 p100
prep_job Voc_FT_4x      2048 p100
prep_job Voc_FT_4x_8k   1536 p70
prep_job Voc_FT_5x      1536 p70

MODELS="htd dich_Voc_FT_litert dich_Voc_FT_2x dich_Voc_FT_3x_h48 dich_Voc_FT_3x_h96 dich_Voc_FT_4x dich_Voc_FT_4x_8k dich_Voc_FT_5x"

echo "== Running 3 shuffled WebGPU passes =="
for p in 1 2 3; do
  bash "$L/r5batch.sh" "dichp$p" $MODELS
done
echo "WEBGPU_BENCH_DONE"
