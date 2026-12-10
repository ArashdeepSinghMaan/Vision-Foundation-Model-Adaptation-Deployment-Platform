# Architecture

```text
configs/*.yaml ──► data_engine ──► shards (WebDataset tar) ──► training ──► checkpoints
                    ingest            manifest.json              5 strategies      │
                    validate          dataset_statistics.json    DDP (gloo/nccl)   ▼
                    preprocess                                   tracking      evaluation
                    shard / stream / Ray Data                                  per-condition
                                                                               robustness
checkpoints ──► optimization/onnx ──► quantization (FP16, INT8) ──► TensorRT (GPU)
                 consistency checks      calibration                     │
                                                                         ▼
          client ──► FastAPI gateway ──► ModelRouter ──► ONNX Runtime (+ dynamic batcher)
                     validation           (model,task)   Triton (HTTP)
                     /metrics                            PyTorch adapters (DINOv2/CLIP/SAM)
                         │
                         └──► Prometheus ──► Grafana   (+ Triton metrics, DCGM exporter)
```

## Key design decisions

**One interface, explicit contracts.** `foundation_models/base.py` defines `VisionModel`
(load / preprocess / forward / postprocess / export). Each family also publishes a
`ModelContract` (input/output shapes, normalisation, notes) that is returned by
`GET /models` and asserted in `tests/unit/test_models_and_config.py`.

**Offline-capable checkpoints.** Every adapter accepts a Hugging Face id, a local
directory, or `random:<preset>`. Presets build the real architecture with random weights
so the full pipeline, tests and CI run without network access to model hubs. Reports
record `pretrained_weights: true/false` so results can never be confused.

**Streaming shards, rank- and worker-aware.** `ShardStream` splits shards across DDP
ranks then DataLoader workers, with a bounded shuffle buffer. The trainer derives an
equal per-rank step count from the manifest so DDP collectives never deadlock on uneven
shards.

**Inference separated from metrics.** `run_inference` produces a predictions table from
any callable (PyTorch model, ORT session, TensorRT engine); `evaluate_predictions` scores
it overall and per environmental condition. The same code scores every precision variant.

**Paired robustness test set.** Each test scene is rendered under all seven conditions, so
per-condition differences are measured on identical content.

**Validation with ground truth.** The dataset generator injects known faults and records
them separately; tests assert the validator finds exactly those.

**Serving.** The router maps (model, task) to a backend. Local backends get a server-side
dynamic batcher (the same idea as Triton's `dynamic_batching`); Triton-hosted models batch
inside Triton. Uploads only, with size, type, decode and dimension checks; no URL
fetching.

**Observability.** Request latency, per-stage latency (preprocess vs model), executed batch
size, queue length, model load time and host/GPU utilisation are exported as Prometheus
metrics so a bottleneck can be attributed to a stage (README §10.4).
