#!/bin/bash
# Pack self-contained tarball for an HTD v2 stage on Lium.
# Usage: bash htd/scripts/stage_v2_bundle.sh <stage_name> <plan_json> <inits_dir>
set -euo pipefail

STAGE_NAME=${1:?stage name}
PLAN=${2:?plan json}
INITS_DIR=${3:?inits dir}
ROOT=/home/kendell/Code/dichroic
STAGE="$ROOT/results/htd_v2/_stage_${STAGE_NAME}"
OUT_TAR="$ROOT/results/htd_v2/_bundle_${STAGE_NAME}.tar"

rm -rf "$STAGE" "$OUT_TAR"
mkdir -p "$STAGE/htd/scripts" "$STAGE/src" "$STAGE/inits" "$STAGE/data/val_clips"

cp "$ROOT/htd/arch.py" "$ROOT/htd/v2_train.py" "$STAGE/htd/"
cp "$ROOT/htd/scripts/launch_v2_8gpu.sh" "$STAGE/htd/scripts/"
chmod +x "$STAGE/htd/scripts/launch_v2_8gpu.sh"
cp "$ROOT/src/fetch_corpus.py" "$ROOT/src/vocft_core.py" "$STAGE/src/"
cp "$PLAN" "$STAGE/stage_plan.json"
cp "$ROOT/dist/Voc_FT_litert/model.onnx" "$STAGE/inits/vocft_t512.onnx"

if [ -d "$INITS_DIR" ] && ls "$INITS_DIR"/*.pt >/dev/null 2>&1; then
  cp "$INITS_DIR"/*.pt "$STAGE/inits/"
fi
if [ -f "$ROOT/htd/cache/weights/04573f0d-f3cf25b2.th" ]; then
  cp "$ROOT/htd/cache/weights/04573f0d-f3cf25b2.th" "$STAGE/inits/"
fi

cp -r "$ROOT/data/sets/musdb30" "$STAGE/data/musdb30"
cp -r "$ROOT/data/sets/musdb30_win_a" "$STAGE/data/musdb30_win_a"
cp -r "$ROOT/data/sets/musdb30_win_b" "$STAGE/data/musdb30_win_b"
for i in $(seq -w 8 27); do
  if [ -f "$ROOT/htd/cache/clips/clip_$i.npy" ]; then
    cp "$ROOT/htd/cache/clips/clip_$i.npy" "$STAGE/data/val_clips/"
  fi
done

tar -cf "$OUT_TAR" -C "$STAGE" .
rm -rf "$STAGE"
ls -lh "$OUT_TAR"
echo "BUNDLE_READY: $OUT_TAR"
