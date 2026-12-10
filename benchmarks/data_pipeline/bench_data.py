"""Data pipeline benchmark (README §15.1).

Compares one full pass over a split (decode + resize + normalise -> float NCHW batches):
  * folder  : map-style PyTorch DataLoader over individual JPEG/JSON files
  * shards  : streaming tar shards (ShardStream) through a PyTorch DataLoader
  * ray     : Ray Data read_webdataset + parallel map_batches
for several worker counts. Each configuration runs in a fresh subprocess so peak RSS and
CPU time are attributable to it. Throughput is the median of ``--repeats`` passes.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import psutil

from common.utils import hardware_info, save_json


def _cpu_seconds(proc: psutil.Process) -> float:
    t = proc.cpu_times()
    total = t.user + t.system + t.children_user + t.children_system
    for c in proc.children(recursive=True):
        try:
            ct = c.cpu_times()
            total += ct.user + ct.system
        except psutil.NoSuchProcess:
            pass
    return total


def run_one(mode: str, workers: int, split: str, batch: int, repeats: int) -> dict:
    import torch

    torch.set_num_threads(1)
    from data_engine.dataloaders.loaders import folder_loader, load_clean_records, stream_loader
    from data_engine.sharding.shards import split_shards

    proc = psutil.Process()
    if mode == "folder":
        recs = load_clean_records(split=split)
        make = lambda: folder_loader("data/raw", recs, batch, workers=workers)  # noqa: E731
    elif mode == "shards":
        make = lambda: stream_loader("data/shards", split, batch, workers=workers)  # noqa: E731
    elif mode == "ray":
        import ray

        from data_engine.distributed.ray_pipeline import iter_torch_batches

        ray.init(num_cpus=max(workers, 1), include_dashboard=False, log_to_driver=False,
                 logging_level="ERROR")
        import ray.data

        ray.data.DataContext.get_current().enable_progress_bars = False
        shards = split_shards("data/shards", split)
        make = lambda: iter_torch_batches(shards, batch_size=batch, concurrency=max(workers, 1))  # noqa: E731
    else:
        raise ValueError(mode)

    rates, first_batch_ms = [], []
    n = 0
    cpu0, wall0 = _cpu_seconds(proc), time.perf_counter()
    for _ in range(repeats):
        t0 = time.perf_counter()
        n = 0
        first = None
        for x, y, *_ in make():
            if first is None:
                first = (time.perf_counter() - t0) * 1000
            n += len(y)
        rates.append(n / (time.perf_counter() - t0))
        first_batch_ms.append(first)
    cpu_util = (_cpu_seconds(proc) - cpu0) / (time.perf_counter() - wall0) / os.cpu_count() * 100
    return {"mode": mode, "workers": workers, "samples": n, "samples_per_s_median": round(statistics.median(rates), 1),
            "samples_per_s_all": [round(r, 1) for r in rates],
            "first_batch_latency_ms_median": round(statistics.median(first_batch_ms), 1),
            "cpu_utilisation_pct": round(cpu_util, 1),
            "peak_rss_mb_main_process": round(proc.memory_info().rss / 2**20, 1)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode")
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--split", default="train")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--out", default="results/data_pipeline/benchmark.json")
    a = p.parse_args()
    if a.mode:  # child process
        print("RESULT " + json.dumps(run_one(a.mode, a.workers, a.split, a.batch, a.repeats)))
        return
    configs = [("folder", 0), ("folder", 2), ("shards", 0), ("shards", 2), ("ray", 2)]
    results = []
    for mode, w in configs:
        out = subprocess.run([sys.executable, "-m", "benchmarks.data_pipeline.bench_data", "--mode", mode,
                              "--workers", str(w), "--split", a.split, "--batch", str(a.batch),
                              "--repeats", str(a.repeats)], capture_output=True, text=True)
        line = [l for l in out.stdout.splitlines() if l.startswith("RESULT ")]
        if not line:
            print(out.stderr[-2000:])
            raise SystemExit(f"{mode} failed")
        r = json.loads(line[0][7:])
        print(json.dumps(r))
        results.append(r)
    disk = sum(f.stat().st_size for f in Path("data/shards", a.split).glob("*.tar"))
    save_json({"split": a.split, "batch_size": a.batch, "repeats": a.repeats,
               "preprocessing": "JPEG decode -> resize 64x64 (INTER_AREA) -> float -> ImageNet normalise",
               "shard_bytes": disk, "hardware": hardware_info(), "results": results}, a.out)


if __name__ == "__main__":
    main()
