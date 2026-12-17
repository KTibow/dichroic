#!/bin/bash
# Pack self-contained tarball for an ablation round on Lium.
# Usage: bash htd/scripts/stage_ablation_bundle.sh <round_num> <plan_json> <inits_dir> [extra_ckpt]
set -euo pipefail

ROUND=${1:?round number}
PLAN=${2:?plan json}
INITS_DIR=${3:?inits dir}
ROOT=/home/kendell/Code/dichroic
STAGE="$ROOT/results/ablation/_stage_r${ROUND}"
OUT_TAR="$ROOT/results/ablation/_bundle_r${ROUND}.tar"

rm -rf "$STAGE" "$OUT_TAR"
mkdir -p "$STAGE/htd/scripts" "$STAGE/src" "$STAGE/inits" "$STAGE/data/val_clips"

cp "$ROOT/htd/arch.py" "$ROOT/htd/ablation_train.py" "$STAGE/htd/"
cp "$ROOT/htd/scripts/launch_ablation_8gpu.sh" "$STAGE/htd/scripts/"
chmod +x "$STAGE/htd/scripts/launch_ablation_8gpu.sh"
cp "$ROOT/src/fetch_corpus.py" "$ROOT/src/vocft_core.py" "$STAGE/src/"
cp "$PLAN" "$STAGE/ablation_plan.json"
cp "$ROOT/dist/Voc_FT_litert/model.onnx" "$STAGE/inits/vocft_t512.onnx"

# Copy init checkpoints referenced in the plan (or 04573f0d if direct-slice mode)
if [ -d "$INITS_DIR" ] && ls "$INITS_DIR"/*.pt >/dev/null 2>&1; then
  cp "$INITS_DIR"/*.pt "$STAGE/inits/"
fi
if [ -f "$ROOT/htd/cache/weights/04573f0d-f3cf25b2.th" ]; then
  cp "$ROOT/htd/cache/weights/04573f0d-f3cf25b2.th" "$STAGE/inits/"
fi

# Copy all 50 musdb30 eval clips + 20 held-out val_clips
cp -r "$ROOT/data/sets/musdb30" "$STAGE/data/musdb30"
for i in $(seq -w 8 27); do
  if [ -f "$ROOT/htd/cache/clips/clip_$i.npy" ]; then
    cp "$ROOT/htd/cache/clips/clip_$i.npy" "$STAGE/data/val_clips/"
  fi
done

tar -cf "$OUT_TAR" -C "$STAGE" .
rm -rf "$STAGE"
ls -lh "$OUT_TAR"
echo "BUNDLE_READY: $OUT_TAR"
