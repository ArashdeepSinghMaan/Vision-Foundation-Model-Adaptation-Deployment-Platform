#!/usr/bin/env bash
# Stage 1: pre-train the proxy backbone on the clear-weather source split.
# Stage 2: adapt it to the mixed adverse-weather train split with each strategy.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/checkpoints results/logs
python -m training.train --config configs/training/pretrain_proxy.yaml 2>&1 | tee results/logs/pretrain_proxy.log
for c in random_linear_probe linear_probe frozen_mlp partial_finetune lora full_finetune; do
  python -m training.train --config configs/training/$c.yaml 2>&1 | tee results/logs/$c.log
done
