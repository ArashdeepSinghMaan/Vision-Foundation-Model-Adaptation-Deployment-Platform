"""Serving benchmark (README §9.5, §15.4).

Starts the FastAPI gateway in a subprocess (uvicorn, 1 worker) and fires real JPEG
uploads from the test split at several concurrency levels, with server-side dynamic
batching on and off. Records P50/P95/P99 latency, requests/s, error rate, mean executed
batch size (scraped from /metrics) and cold start (process start -> healthy).
The load generator shares the CPU with the server, so absolute numbers are a lower bound.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import yaml

from common.utils import LatencyStats, hardware_info, save_json


def _jpegs(n: int) -> list[bytes]:
    from data_engine.sharding.shards import iter_tar, split_shards

    out = []
    for sh in split_shards("data/shards", "test"):
        for s in iter_tar(sh):
            out.append(s["jpg"])
            if len(out) >= n:
                return out
    return out


def start_server(cfg: dict, port: int) -> tuple[subprocess.Popen, float, str]:
    tmp = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
    yaml.safe_dump(cfg, tmp)
    tmp.close()
    env = {**os.environ, "VFP_SERVING_CONFIG": tmp.name}
    t0 = time.perf_counter()
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "serving.api.app:app", "--port", str(port),
                             "--log-level", "warning"], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    for _ in range(600):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                return proc, time.perf_counter() - t0, tmp.name
        except httpx.HTTPError:
            pass
        time.sleep(0.05)
    proc.kill()
    raise RuntimeError(proc.stderr.read().decode()[-2000:])


async def load(port: int, jpegs: list[bytes], concurrency: int, total: int) -> dict:
    lat = LatencyStats()
    errors = 0
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency, max_keepalive_connections=concurrency)
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", limits=limits, timeout=30) as c:
        async def one(i: int):
            nonlocal errors
            async with sem:
                t = time.perf_counter()
                r = await c.post("/predict/classify?model=terrain_vit",
                                 files={"file": ("x.jpg", jpegs[i % len(jpegs)], "image/jpeg")})
                lat.add((time.perf_counter() - t) * 1000)
                if r.status_code != 200:
                    errors += 1
        for i in range(min(20, total)):  # warm-up
            await one(i)
        lat.samples_ms.clear()
        errors = 0
        t0 = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(total)))
        wall = time.perf_counter() - t0
    return {"concurrency": concurrency, "requests": total, "rps": round(total / wall, 1),
            "error_rate": errors / total, **lat.summary()}


def mean_batch(port: int) -> float | None:
    txt = httpx.get(f"http://127.0.0.1:{port}/metrics").text
    s = re.search(r'vfp_batch_size_sum\{model="terrain_vit"\} ([0-9.e+]+)', txt)
    c = re.search(r'vfp_batch_size_count\{model="terrain_vit"\} ([0-9.e+]+)', txt)
    return round(float(s.group(1)) / float(c.group(1)), 2) if s and c and float(c.group(1)) else None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/deployment/serving.yaml")
    p.add_argument("--requests", type=int, default=600)
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 16, 32])
    p.add_argument("--out", default="results/serving/load_test.json")
    a = p.parse_args()
    base = yaml.safe_load(open(a.config))
    base["models"] = {"terrain_vit": base["models"]["terrain_vit"]}
    jpegs = _jpegs(256)
    out = {"hardware": hardware_info(), "payload": "80x80 JPEG from test split (~3 KB)", "runs": {}}
    for mode in ("no_batching", "dynamic_batching"):
        cfg = json.loads(json.dumps(base))
        if mode == "no_batching":
            cfg["models"]["terrain_vit"].pop("dynamic_batching", None)
        port = 8100 if mode == "no_batching" else 8101
        proc, cold, tmp = start_server(cfg, port)
        rows = []
        try:
            for conc in a.concurrency:
                r = asyncio.run(load(port, jpegs, conc, a.requests))
                rows.append(r)
                print(mode, json.dumps(r))
            out["runs"][mode] = {"cold_start_s": round(cold, 2), "mean_executed_batch": mean_batch(port),
                                 "results": rows, "config": cfg["models"]["terrain_vit"]}
        finally:
            proc.terminate()
            proc.wait()
            Path(tmp).unlink()
    save_json(out, a.out)


if __name__ == "__main__":
    main()
