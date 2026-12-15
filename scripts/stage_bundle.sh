#!/bin/bash
# Stage a self-contained bundle for zero-waste MI355X deployment.
# Run on minibot BEFORE clicking "Request a node" on National Compute.
set -euo pipefail

# Inputs (the ones used for the published models lived in vocal-frontier's work/ folder, since deleted):
#   TEACHER      Voc_FT with dim_t 512, fp32 ONNX (vocft_t512.onnx)
#   VF_STUDENTS  folder with the pruned, least-squares-refit student inits listed below
#   EVAL_SETS    folder with musdb30 / cc30 (eval/make_sets.py)
ROOT=$(cd "$(dirname "$0")/.." && pwd)
: "${TEACHER:?set TEACHER to vocft_t512.onnx}" "${VF_STUDENTS:?set VF_STUDENTS to the folder of student inits}"
EVAL_SETS=${EVAL_SETS:-$ROOT/data/sets}

STAGE="$ROOT/staging/mi355x"
rm -rf "$STAGE"
mkdir -p "$STAGE/inits" "$STAGE/data/sets"

echo "== Copying code & configs =="
cp -r "$ROOT/src" "$STAGE/src"
cp -r "$ROOT/configs" "$STAGE/configs"
mkdir -p "$STAGE/scripts"
cp "$ROOT/scripts/launch_mi355x.sh" "$STAGE/scripts/launch_mi355x.sh"
chmod +x "$STAGE/scripts/launch_mi355x.sh"

echo "== Copying teacher & 8 student LS-refit inits =="
cp "$TEACHER" "$STAGE/inits/vocft_t512.onnx"
for f in \
  r3_G2.ls.onnx \
  d_G2_K1536.ls.onnx \
  r5_5x_K1536_e16_x10.ls.onnx \
  g1b_e32d48_p70d_h48.ls.onnx \
  d_G2_K1536_h48.ls.onnx \
  d_K2048_d32_noL0TDF.ls.onnx \
  r5_5x_K1536_d32_x11.ls.onnx
do
  if [ ! -f "$VF_STUDENTS/$f" ]; then
    echo "ERROR: missing student init $VF_STUDENTS/$f" >&2
    exit 1
  fi
  cp "$VF_STUDENTS/$f" "$STAGE/inits/$f"
done

echo "== Copying eval sets (musdb30, cc30) =="
for s in musdb30 cc30; do
  cp -r "$EVAL_SETS/$s" "$STAGE/data/sets/$s"
done

echo "== Packing tarball =="
mkdir -p "$ROOT/staging"
tar -cf "$ROOT/staging/dichroic_mi355x.tar" -C "$STAGE" .
ls -lh "$ROOT/staging/dichroic_mi355x.tar"
echo "BUNDLE READY: $ROOT/staging/dichroic_mi355x.tar"
