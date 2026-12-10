"""DDP scaling benchmark (README §6.4, §15.2).

Runs the same full fine-tuning config for a few epochs as:
  * 1 process x 1 thread   (per-worker baseline)
  * 1 process x N threads  (same total cores, no DDP)
  * N processes x 1 thread (torchrun DDP; Gloo on CPU, NCCL on GPU)
Scaling efficiency = throughput(N procs) / (N x throughput(1 proc x 1 thread)).
On a multi-GPU box run with --gpus to launch one process per GPU instead.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from common.utils import hardware_info, save_json


def run(name: str, nproc: int, threads: int, config: str, epochs: int) -> dict:
    out_name = f"ddp_bench_{name}"
    sets = [f"training.epochs={epochs}", f"training.threads_per_rank={threads}", f"experiment.name={out_name}",
            "dataset.eval_splits=[\"validation\"]"]
    if nproc == 1:
        cmd = [sys.executable, "-m", "training.train", "--config", config, "--set", *sets]
    else:
        cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={nproc}",
               "-m", "training.train", "--config", config, "--set", *sets]
    env = {**os.environ, "OMP_NUM_THREADS": str(threads)}
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if proc.returncode:
        raise SystemExit(proc.stderr[-3000:])
    rep = json.loads((Path("results/runs") / out_name / "report.json").read_text())
    hist = rep["history"]
    steady = hist[1:] if len(hist) > 1 else hist  # drop the first epoch (warm-up)
    return {"name": name, "processes": nproc, "threads_per_process": threads,
            "samples_per_s": round(sum(h["train_samples_per_s_global"] for h in steady) / len(steady), 1),
            "epoch_seconds": round(sum(h["epoch_seconds"] for h in steady) / len(steady), 2),
            "final_val_accuracy": hist[-1]["val_accuracy"], "history": hist}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/training/full_finetune.yaml")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--nproc", type=int, default=2)
    p.add_argument("--out", default="results/training/ddp_scaling.json")
    a = p.parse_args()
    runs = [run("1proc_1thread", 1, 1, a.config, a.epochs),
            run(f"1proc_{a.nproc}threads", 1, a.nproc, a.config, a.epochs),
            run(f"{a.nproc}proc_ddp_1thread", a.nproc, 1, a.config, a.epochs)]
    base = runs[0]["samples_per_s"]
    for r in runs:
        r["speedup_vs_1proc_1thread"] = round(r["samples_per_s"] / base, 2)
        r["scaling_efficiency"] = round(r["samples_per_s"] / (base * r["processes"] * r["threads_per_process"]), 2)
        print(json.dumps({k: v for k, v in r.items() if k != "history"}))
    save_json({"config": a.config, "epochs": a.epochs, "backend": "gloo (CPU)", "hardware": hardware_info(),
               "runs": runs}, a.out)


if __name__ == "__main__":
    main()
