#!/bin/bash
# Every in-browser speed number in the README, measured in one sitting on this machine (Ryzen 5 3501U, Radeon Vega 8,
# Chromium 153, LiteRT.js 2.6.0). Run on an otherwise idle machine: this APU's GPU clock drops when the CPU is busy.
# Writes results/browser/*.
#
#   bash bench/run_browser.sh <Composer checkout> <Composer bench build> <models dir> <3.5 min song> <60 s song>
#
# The Composer bench build is Composer built with its local bench page (src/bench-sep.ts) and
# VITE_VOCAL_MODEL_BASE_URL=http://127.0.0.1:8796; <models dir> holds its htdemucs_fp16_v2.onnx / htdemucs_fp32.onnx.
#
# 1. composer_*.jsonl   Composer itself separating a whole song: HTDemucs on ONNX Runtime Web (the baseline) and the
#                       Dichroic models it ships, on WebGPU and on the CPU. Model load is excluded.
# 2. song_*.jsonl       Every Dichroic model on a whole song with Composer's host code (STFT, iSTFT, chunk loop;
#                       bench/composer_host.mjs), LiteRT.js fp16 WebGPU / 1-thread WASM as Composer runs it.
# 3. litert_*.jsonl     The same models alone, per chunk (no STFT), with each output checked against ONNX Runtime fp32.
# 4. htd_engine.json    The HTDemucs family in vocal-frontier's WebGPU engine (htd/engine), per chunk: the fastest
#                       engine known for it.
set -euo pipefail
cd "$(dirname "$0")/.."
COMPOSER=$1 DIST=$2 MODELS=$3 SONG=$4 SHORT=$5
OUT=results/browser
mkdir -p $OUT
stamp() { echo "# $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"; }

{ stamp; node bench/composer_bench.mjs "$DIST" "$MODELS" "$SONG" fp16 dichroic-5x dichroic-4x dichroic-3x dichroic-2x voc-ft --reps=3; stamp; } | tee $OUT/composer_webgpu.jsonl
{ stamp; MIN_FREE_MB=3000 KILL_FREE_MB=600 node bench/composer_bench.mjs "$DIST" "$MODELS" "$SHORT" fp32:wasm dichroic-5x:wasm dichroic-3x:wasm voc-ft:wasm --reps=1; stamp; } | tee $OUT/composer_wasm.jsonl
{ stamp; node bench/litert_bench.mjs data/bench/song_webgpu.json --passes=3 --composer="$COMPOSER"; stamp; } | tee $OUT/song_webgpu.jsonl
{ stamp; node bench/litert_bench.mjs data/bench/song_wasm.json --passes=1 --composer="$COMPOSER"; stamp; } | tee $OUT/song_wasm.jsonl
{ stamp; node bench/litert_bench.mjs data/bench/litert_webgpu.json --passes=3; stamp; } | tee $OUT/litert_webgpu.jsonl
{ stamp; node bench/litert_bench.mjs data/bench/litert_wasm.json --passes=1; stamp; } | tee $OUT/litert_wasm.jsonl
{ stamp; node htd/bench/bench_gpu.mjs data/bench/htd_engine.json; stamp; } | tee $OUT/htd_engine.json
