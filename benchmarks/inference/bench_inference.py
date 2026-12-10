"""Inference benchmark across runtimes and precisions (README §8.3, §15.3).

Variants: PyTorch FP32, PyTorch BF16 autocast, ONNX Runtime FP32 / FP16 / INT8-dynamic /
INT8-static. Each variant runs in its own subprocess (clean peak-RSS measurement) with
the same thread count, on the same real test images. Accuracy and logit deviation are
measured against the PyTorch FP32 reference on the full paired-robustness test split.
TensorRT variants are produced by optimization/tensorrt and need an NVIDIA GPU.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from common.utils import LatencyStats, hardware_info, save_json

VARIANTS = ["pytorch_fp32", "pytorch_bf16", "onnx_fp32", "onnx_fp16", "onnx_int8_dynamic", "onnx_int8_static"]


def _test_arrays(shards: str, image_size: int):
    from data_engine.dataloaders.loaders import stream_loader

    xs, ys = [], []
    for x, y, _ in stream_loader(shards, "test", 256, image_size):
        xs.append(x.numpy())
        ys.append(y.numpy())
    return np.concatenate(xs), np.concatenate(ys)


def _predictor(variant: str, checkpoint: str, onnx_dir: Path, threads: int):
    if variant.startswith("pytorch"):
        import torch

        torch.set_num_threads(threads)
        from optimization.onnx.export_classifier import ServingWrapper, load_trained

        model, _ = load_trained(checkpoint)
        w = ServingWrapper(model).eval()
        bf16 = variant.endswith("bf16")

        def run(x: np.ndarray) -> np.ndarray:
            with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
                return w(torch.from_numpy(x))[0].float().numpy()
        size = sum(p.numel() * p.element_size() for p in model.parameters())
        if bf16:
            size //= 2
        return run, size
    from optimization.onnx.export import ort_session

    path = onnx_dir / f"terrain_vit_{variant.removeprefix('onnx_')}.onnx"
    sess = ort_session(path, threads)
    name = sess.get_inputs()[0].name
    return (lambda x: sess.run(["logits"], {name: x})[0].astype(np.float32)), path.stat().st_size


def run_variant(variant: str, checkpoint: str, onnx_dir: str, shards: str, image_size: int, threads: int,
                iters: int) -> dict:
    import psutil

    x_test, y_test = _test_arrays(shards, image_size)
    rss0 = psutil.Process().memory_info().rss
    t0 = time.perf_counter()
    run, size = _predictor(variant, checkpoint, Path(onnx_dir), threads)
    load_s = time.perf_counter() - t0
    for _ in range(20):
        run(x_test[:1])
    lat = LatencyStats()
    for i in range(iters):
        x = x_test[i % len(x_test)][None]
        t = time.perf_counter()
        run(x)
        lat.add((time.perf_counter() - t) * 1000)
    b = 64
    run(x_test[:b])
    t = time.perf_counter()
    n = 0
    for i in range(0, len(x_test) - b + 1, b):
        run(x_test[i:i + b])
        n += b
    tput = n / (time.perf_counter() - t)
    logits = np.concatenate([run(x_test[i:i + 256]) for i in range(0, len(x_test), 256)])
    return {"variant": variant, "model_bytes": int(size), "load_seconds": round(load_s, 3),
            "latency_batch1": lat.summary(), "throughput_batch64_sps": round(tput, 1),
            "accuracy": float((logits.argmax(1) == y_test).mean()),
            "peak_rss_mb": round(psutil.Process().memory_info().rss / 2**20, 1),
            "rss_delta_after_load_mb": round((psutil.Process().memory_info().rss - rss0) / 2**20, 1),
            "_logits": logits.tolist()}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--onnx-dir", default="results/optimization")
    p.add_argument("--shards", default="data/shards")
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--threads", type=int, default=os.cpu_count() or 1)
    p.add_argument("--iters", type=int, default=300)
    p.add_argument("--variant")
    p.add_argument("--out", default="results/optimization/precision_benchmark.json")
    a = p.parse_args()
    if a.variant:
        r = run_variant(a.variant, a.checkpoint, a.onnx_dir, a.shards, a.image_size, a.threads, a.iters)
        Path("/tmp/_bench_variant.json").write_text(json.dumps(r))
        return
    results, ref = [], None
    for v in VARIANTS:
        proc = subprocess.run([sys.executable, "-m", "benchmarks.inference.bench_inference", "--checkpoint",
                               a.checkpoint, "--onnx-dir", a.onnx_dir, "--variant", v, "--threads", str(a.threads),
                               "--iters", str(a.iters), "--image-size", str(a.image_size)],
                              capture_output=True, text=True)
        if proc.returncode:
            print(proc.stderr[-3000:])
            results.append({"variant": v, "error": proc.stderr.strip().splitlines()[-1]})
            continue
        r = json.loads(Path("/tmp/_bench_variant.json").read_text())
        logits = np.array(r.pop("_logits"))
        if ref is None:
            ref = logits
        r["max_abs_logit_diff_vs_fp32"] = round(float(np.abs(logits - ref).max()), 6)
        r["argmax_agreement_vs_fp32"] = round(float((logits.argmax(1) == ref.argmax(1)).mean()), 4)
        print(json.dumps({k: r[k] for k in ("variant", "model_bytes", "throughput_batch64_sps", "accuracy")}
                         | {"p50": r["latency_batch1"]["p50_ms"]}))
        results.append(r)
    save_json({"checkpoint": a.checkpoint, "threads": a.threads, "image_size": a.image_size,
               "test_samples": 2100, "latency_iters": a.iters, "hardware": hardware_info(),
               "results": results}, a.out)


if __name__ == "__main__":
    main()
