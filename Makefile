PY ?= python
.PHONY: data validate shards bench-data train-suite ddp export quantize bench-inference profile distill serve bench-serving test lint all

data:            ## generate SynthTerrain-AW (stand-in dataset) with injected faults
	$(PY) -m data_engine.ingestion.synthetic --root data/raw
validate:        ## validation report + clean manifest
	$(PY) -m data_engine.validation.validator --root data/raw --out data/processed
shards:          ## WebDataset-style shards + manifest + statistics
	$(PY) -m data_engine.sharding.shards --samples-per-shard 500
bench-data:
	$(PY) -m benchmarks.data_pipeline.bench_data
train-suite:     ## proxy pre-training + all adaptation strategies
	scripts/run_adaptation_experiments.sh
ddp:
	$(PY) -m benchmarks.training.ddp_scaling
export:
	$(PY) -m optimization.onnx.export_classifier --checkpoint $(CKPT)
quantize:
	$(PY) -m optimization.quantization.convert
bench-inference:
	$(PY) -m benchmarks.inference.bench_inference --checkpoint $(CKPT)
profile:
	$(PY) -m optimization.profiling.profile_pipeline --checkpoint $(CKPT)
distill:
	$(PY) -m optimization.distillation.distill --teacher $(CKPT)
serve:
	uvicorn serving.api.app:app --port 8080
bench-serving:
	$(PY) -m benchmarks.serving.load_test
test:
	pytest -q
lint:
	ruff check .
all: data validate shards bench-data train-suite
