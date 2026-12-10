# Deployment guide

## 1. Local (CPU, verified)

```bash
pip install -r requirements/dev.txt
make data validate shards                    # dataset -> validated -> sharded
make train-suite                             # proxy pre-training + adaptation strategies
CKPT=results/runs/dinov2tiny_proxy_lora/best.pt
make export CKPT=$CKPT                       # ONNX + numerical-consistency report
make quantize                                # FP16 / INT8-dynamic / INT8-static ONNX
make serve                                   # FastAPI gateway on :8080
curl -F file=@image.jpg "localhost:8080/predict/classify?model=terrain_vit"
curl localhost:8080/metrics                  # Prometheus exposition
```

## 2. Pretrained foundation models (needs huggingface.co)

Set `checkpoint:` in a training config to `facebook/dinov2-small` (or `-base`) and
`dataset.image_size` to a multiple of 14 (e.g. 224). In `configs/deployment/serving.yaml`
set `enabled: true` for `dinov2`, `clip` and `sam`. Nothing else changes.

## 3. GPU: TensorRT + Triton (not run in the development environment)

```bash
# Engines (FP32/FP16) + timings
optimization/tensorrt/trtexec_benchmark.sh results/optimization/terrain_vit_fp32.onnx 64
# INT8 with entropy calibration on 512 training images, validated against ONNX Runtime
python -m optimization.tensorrt.build_engine --onnx results/optimization/terrain_vit_fp32.onnx \
    --engine results/optimization/terrain_vit_int8.plan --precision int8 --validate
# Triton
cp results/optimization/terrain_vit_fp32.onnx serving/triton/model_repository/terrain_vit/1/model.onnx
serving/triton/run_triton.sh
# Point the gateway at Triton: enable `terrain_vit_triton` in configs/deployment/serving.yaml
```

Hardware notes from README §16:

| Device | Notes |
|---|---|
| RTX 4060 8 GB | FP16 Tensor Cores; use `instance_group count: 2` for the small ViT |
| Quadro P6000 24 GB | Pascal (sm_61): no Tensor Cores and slow FP16 - expect FP16 ≈ FP32; INT8 via DP4A |
| Jetson AGX Orin | Build engines **on the device** (engines are not portable); use `trtexec --useDLACore=0` to try DLA |

## 4. Full stack with monitoring

```bash
cd docker && docker compose up -d          # gateway, triton, dcgm-exporter, prometheus, grafana
# Grafana :3000 -> dashboard "Vision Foundation Platform - Inference"
```
CPU-only hosts: `docker compose up gateway prometheus grafana`.

## 5. Multi-GPU training

```bash
torchrun --standalone --nproc_per_node=2 -m training.train --config configs/training/full_finetune.yaml
python -m benchmarks.training.ddp_scaling --nproc 2      # scaling-efficiency report
```
