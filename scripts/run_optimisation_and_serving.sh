#!/usr/bin/env bash
# DDP scaling, ONNX export + consistency, precision conversion, inference benchmark,
# profiling, distillation and the serving load test. Run after run_adaptation_experiments.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
CKPT=${CKPT:-results/runs/dinov2tiny_proxy_full/best.pt}
mkdir -p results/logs
python -m benchmarks.training.ddp_scaling 2>&1 | tee results/logs/ddp_scaling.log
python -m optimization.onnx.export_classifier --checkpoint "$CKPT" 2>&1 | tee results/logs/export.log
python -m optimization.quantization.convert 2>&1 | tee results/logs/quantize.log
python -m benchmarks.inference.bench_inference --checkpoint "$CKPT" 2>&1 | tee results/logs/bench_inference.log
python -m optimization.profiling.profile_pipeline --checkpoint "$CKPT" 2>&1 | tee results/logs/profile.log
python -m optimization.distillation.distill --teacher "$CKPT" 2>&1 | tee results/logs/distill.log
python -m benchmarks.serving.load_test 2>&1 | tee results/logs/load_test.log
