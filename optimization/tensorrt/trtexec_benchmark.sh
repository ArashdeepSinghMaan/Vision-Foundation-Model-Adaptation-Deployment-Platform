#!/usr/bin/env bash
# Build + benchmark TensorRT engines with trtexec (NVIDIA GPU required; not run in dev env).
# Usage: optimization/tensorrt/trtexec_benchmark.sh results/optimization/terrain_vit_fp32.onnx 64
set -euo pipefail
ONNX=${1:-results/optimization/terrain_vit_fp32.onnx}; S=${2:-64}; OUT=results/optimization/tensorrt
mkdir -p "$OUT"
SHAPES="--minShapes=pixel_values:1x3x${S}x${S} --optShapes=pixel_values:16x3x${S}x${S} --maxShapes=pixel_values:64x3x${S}x${S}"
for P in fp32 fp16; do
  FLAG=""; [ "$P" = fp16 ] && FLAG="--fp16"
  trtexec --onnx="$ONNX" $SHAPES $FLAG --saveEngine="$OUT/terrain_vit_$P.plan" \
          --shapes=pixel_values:1x3x${S}x${S} --iterations=500 --warmUp=500 \
          --exportTimes="$OUT/times_${P}_b1.json" | tee "$OUT/trtexec_${P}_b1.log"
  trtexec --loadEngine="$OUT/terrain_vit_$P.plan" --shapes=pixel_values:64x3x${S}x${S} \
          --iterations=200 | tee "$OUT/trtexec_${P}_b64.log"
done
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$OUT/gpu.csv"
