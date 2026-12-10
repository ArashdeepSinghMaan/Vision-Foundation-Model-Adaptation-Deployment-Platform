#!/usr/bin/env bash
# Start Triton with the model repository (NVIDIA GPU + Docker with nvidia-container-toolkit).
# Not run in the development environment. Copy the exported ONNX first:
#   cp results/optimization/terrain_vit_fp32.onnx serving/triton/model_repository/terrain_vit/1/model.onnx
set -euo pipefail
IMAGE=${TRITON_IMAGE:-nvcr.io/nvidia/tritonserver:24.08-py3}
docker run --rm --gpus all -p 8000:8000 -p 8001:8001 -p 8002:8002 \
  -v "$(pwd)/serving/triton/model_repository:/models" "$IMAGE" \
  tritonserver --model-repository=/models --strict-model-config=true --metrics-port=8002
# Benchmark: perf_analyzer -m terrain_vit -u localhost:8001 -i grpc --concurrency-range 1:32:2 \
#   --shape pixel_values:3,64,64 -f results/serving/perf_analyzer_terrain_vit.csv
