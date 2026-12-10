"""Profile the inference request path and test one targeted optimisation (README §8.4).

1. Stage breakdown: JPEG decode -> preprocess -> model (ONNX Runtime) -> postprocess,
   timed per stage at batch 1 and batch 32 on real test images.
2. Operator profile of the PyTorch model with ``torch.profiler`` (top ops by self CPU time).
3. Targeted optimisation of the preprocessing stage: per-image NumPy baseline vs a fused
   batch path (``cv2.dnn.blobFromImages`` + one in-place normalisation). Outputs are
   checked for numerical equivalence before timings are compared.
On GPU, run the same script with Nsight Systems (``nsys profile -t cuda,nvtx python ...``)
and see optimization/profiling/cuda_kernels for the CUDA version of the fused kernel.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time

import cv2
import numpy as np

from common.utils import hardware_info, save_json
from foundation_models.base import IMAGENET_MEAN, IMAGENET_STD

MEAN = np.array(IMAGENET_MEAN, np.float32)
STD = np.array(IMAGENET_STD, np.float32)


def preprocess_baseline(images_bgr: list[np.ndarray], size: int) -> np.ndarray:
    out = []
    for im in images_bgr:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
        x = im.astype(np.float32) / 255.0
        x = (x - MEAN) / STD
        out.append(x.transpose(2, 0, 1))
    return np.stack(out)


def preprocess_fused(images_bgr: list[np.ndarray], size: int) -> np.ndarray:
    # blobFromImages does resize + BGR->RGB swap + scale + mean-subtract + HWC->NCHW in C++.
    resized = [cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA) for im in images_bgr]
    blob = cv2.dnn.blobFromImages(resized, scalefactor=1 / 255.0, size=(size, size),
                                  mean=tuple(float(m * 255) for m in MEAN), swapRB=True, crop=False)
    blob *= (1.0 / STD).reshape(1, 3, 1, 1)
    return blob


def _time(fn, repeats: int) -> list[float]:
    ts = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t) * 1000)
    return ts


def main() -> None:
    from data_engine.sharding.shards import iter_tar, split_shards
    from optimization.onnx.export import ort_session

    p = argparse.ArgumentParser()
    p.add_argument("--onnx", default="results/optimization/terrain_vit_fp32.onnx")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--out", default="results/optimization/profiling_report.json")
    a = p.parse_args()
    s = a.image_size
    jpegs = [smp["jpg"] for sh in split_shards("data/shards", "test")[:1] for smp in iter_tar(sh)][:256]
    decoded = [cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for j in jpegs]
    sess = ort_session(a.onnx)
    inp = sess.get_inputs()[0].name

    def softmax(z):
        e = np.exp(z - z.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)

    stages = {}
    for bs in (1, 32):
        rec = {k: [] for k in ("decode", "preprocess", "model", "postprocess")}
        for i in range(0, 256 - bs + 1, bs):
            t0 = time.perf_counter()
            ims = [cv2.imdecode(np.frombuffer(j, np.uint8), cv2.IMREAD_COLOR) for j in jpegs[i:i + bs]]
            t1 = time.perf_counter()
            x = preprocess_baseline(ims, s)
            t2 = time.perf_counter()
            logits = sess.run(["logits"], {inp: x})[0]
            t3 = time.perf_counter()
            _ = softmax(logits).argmax(1)
            t4 = time.perf_counter()
            for k, (u, v) in zip(rec, ((t0, t1), (t1, t2), (t2, t3), (t3, t4))):
                rec[k].append((v - u) * 1000)
        med = {k: statistics.median(v) for k, v in rec.items()}
        total = sum(med.values())
        stages[f"batch_{bs}"] = {k: {"median_ms": round(v, 4), "share_pct": round(100 * v / total, 1)}
                                 for k, v in med.items()} | {"total_ms": round(total, 3)}

    # Operator-level profile of the PyTorch model.
    import torch
    from torch.profiler import ProfilerActivity, profile

    from optimization.onnx.export_classifier import ServingWrapper, load_trained

    model, _ = load_trained(a.checkpoint)
    w = ServingWrapper(model).eval()
    x = torch.from_numpy(preprocess_baseline(decoded[:32], s))
    with torch.inference_mode():
        for _ in range(3):
            w(x)
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            for _ in range(10):
                w(x)
    ka = prof.key_averages()
    tot = sum(e.self_cpu_time_total for e in ka)
    top_ops = sorted(ka, key=lambda e: e.self_cpu_time_total, reverse=True)[:8]
    ops = [{"op": e.key, "self_cpu_ms_per_iter": round(e.self_cpu_time_total / 1000 / 10, 3),
            "share_pct": round(100 * e.self_cpu_time_total / tot, 1), "calls_per_iter": e.count // 10}
           for e in top_ops]

    # Targeted optimisation: preprocessing.
    opt = {}
    for bs in (1, 32, 256):
        batch = decoded[:bs]
        ref, fused = preprocess_baseline(batch, s), preprocess_fused(batch, s)
        diff = float(np.abs(ref - fused).max())
        reps = 200 if bs < 256 else 30
        _time(lambda: preprocess_baseline(batch, s), 5)
        b = statistics.median(_time(lambda: preprocess_baseline(batch, s), reps))
        f = statistics.median(_time(lambda: preprocess_fused(batch, s), reps))
        opt[f"batch_{bs}"] = {"baseline_ms": round(b, 4), "fused_ms": round(f, 4), "speedup": round(b / f, 2),
                              "max_abs_diff": diff}
    rep = {"hardware": hardware_info(), "stage_breakdown_onnxruntime_fp32": stages, "torch_top_ops_batch32": ops,
           "preprocessing_optimisation": opt}
    save_json(rep, a.out)
    print(json.dumps({"stages": stages, "opt": opt}, indent=1))


if __name__ == "__main__":
    main()
