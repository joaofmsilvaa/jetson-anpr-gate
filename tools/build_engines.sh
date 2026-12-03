#!/bin/bash
# Build TensorRT FP16 engines from the prepared ONNX models, on this Jetson.
# Engines depend on the device and TensorRT version: always build them here, never copy.
#
# Usage: [FORCE=1] [DET_SIZES="512 384"] tools/build_engines.sh [models_dir] [engines_dir]
#   FORCE=1 rebuilds even when engines look up to date (e.g. after a system/driver update).
#   defaults: models/prepared  models/engines
# Takes ~10 min for the detector and ~3 min for the OCR on a Nano. Do not run other
# heavy jobs at the same time (4 GB shared between CPU and GPU).
set -euo pipefail

MODELS=${1:-models/prepared}
ENGINES=${2:-models/engines}
TRTEXEC=/usr/src/tensorrt/bin/trtexec
mkdir -p "$ENGINES"

build() {  # onnx engine [extra trtexec args...]
    local onnx=$1 engine=$2; shift 2
    if [ -z "${FORCE:-}" ] && [ -s "$engine" ] && [ "$engine" -nt "$onnx" ]; then
        echo "up to date: $engine"; return 0
    fi
    echo "building $engine ..."
    local log="$engine.log"
    if "$TRTEXEC" --onnx="$onnx" --saveEngine="$engine.tmp" --fp16 --workspace=512 "$@" >"$log" 2>&1; then
        mv "$engine.tmp" "$engine"
        grep -E "GPU Compute Time" "$log" | head -1 || true
    else
        rm -f "$engine.tmp"
        echo "FAILED: see $log" >&2
        grep -E "\[E\]" "$log" | head -5 >&2
        return 1
    fi
}

# Detector input sizes to build (space separated). 512 is the default model (see docs/PLAN.md).
for size in ${DET_SIZES:-512}; do
    build "$MODELS/yolo-v9-t-$size-license-plates-end2end_op16.onnx" \
          "$ENGINES/yolo-v9-t-$size-license-plates-end2end_op16.engine"
done
build "$MODELS/cct_s_v2_global_f32in.onnx" "$ENGINES/cct_s_v2_global_f32in.engine" \
      --minShapes=input:1x64x128x3 --optShapes=input:1x64x128x3 --maxShapes=input:4x64x128x3
echo "engines in $ENGINES"
