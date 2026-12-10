"""Config-driven training entry point (README §6.3-6.4).

Single process:   python -m training.train --config configs/training/lora.yaml
Multi-process DDP: torchrun --nproc_per_node=N -m training.train --config ...
(backend: NCCL on GPU, Gloo on CPU). Rank 0 owns logging, checkpoints and reports.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch import nn

from common.utils import load_config, peak_rss_mb, save_json, set_seed
from data_engine.dataloaders.loaders import stream_loader
from evaluation.evaluator import build_report, evaluate_predictions, run_inference
from training.adaptation import apply_strategy, parameter_report
from training.model import build_classifier, load_checkpoint, save_checkpoint
from training.tracking import Tracker


def setup_distributed() -> tuple[int, int, torch.device]:
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    if world > 1 and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend)
    if torch.cuda.is_available():
        local = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local)
        return rank, world, torch.device("cuda", local)
    return rank, world, torch.device("cpu")


def steps_per_epoch(loader, world: int, batch: int, manifest: dict[str, Any], split: str) -> int:
    """Equal step count on every rank (DDP requires matching collectives). Uses the
    smallest per-rank sample count implied by this epoch's shard assignment."""
    counts = {Path(s["file"]).name: s["samples"] for s in manifest["splits"][split]["shards"]}
    ds = loader.dataset
    per_rank = [sum(counts[Path(p).name] for p in ds.rank_shards(r)) for r in range(world)]
    return min(per_rank) // batch


@torch.no_grad()
def distributed_accuracy(model: nn.Module, loader, device) -> float:
    model.eval()
    correct = torch.zeros(2, dtype=torch.float64)
    for x, y, _ in loader:
        correct[0] += (model(x.to(device)).argmax(-1).cpu() == y).sum()
        correct[1] += len(y)
    if dist.is_initialized():
        dist.all_reduce(correct)
    return float(correct[0] / correct[1])


def train(cfg: dict[str, Any]) -> dict[str, Any]:
    rank, world, device = setup_distributed()
    set_seed(cfg["experiment"]["seed"] + rank)
    torch.set_num_threads(cfg["training"].get("threads_per_rank", max(1, (os.cpu_count() or 1) // world)))
    tr, dcfg, mcfg = cfg["training"], cfg["dataset"], cfg["model"]
    out_dir = Path(cfg["experiment"].get("output_dir", "results/runs")) / cfg["experiment"]["name"]
    shard_root = dcfg.get("shards", "data/shards")
    manifest = json.loads((Path(shard_root) / "metadata" / "manifest.json").read_text())
    classes = manifest["classes"]

    model = build_classifier(mcfg["checkpoint"], len(classes), mcfg.get("head", "linear"))
    model = apply_strategy(model, mcfg["adaptation"], mcfg).to(device)
    params = parameter_report(model)
    ddp_model: nn.Module = model
    if world > 1:
        # DINOv2's mask_token is only used for masked-image pre-training and never receives a
        # gradient here; DDP's reducer requires every trainable parameter to get one.
        emb = getattr(getattr(model.backbone, "base_model", model.backbone), "embeddings", None)
        if emb is None and hasattr(model.backbone, "get_base_model"):
            emb = model.backbone.get_base_model().embeddings
        if emb is not None and getattr(emb, "mask_token", None) is not None:
            emb.mask_token.requires_grad = False
        ddp_model = nn.parallel.DistributedDataParallel(model, find_unused_parameters=False)

    train_loader = stream_loader(shard_root, dcfg["train_split"], tr["batch_size"], dcfg["image_size"], train=True,
                                 workers=tr.get("workers", 0), shuffle_buffer=tr.get("shuffle_buffer", 1000),
                                 seed=cfg["experiment"]["seed"], rank=rank, world_size=world)
    val_loader = stream_loader(shard_root, dcfg["validation_split"], 256, dcfg["image_size"],
                               rank=rank, world_size=world)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=tr["learning_rate"],
                            weight_decay=tr.get("weight_decay", 0.0))
    steps = steps_per_epoch(train_loader, world, tr["batch_size"], manifest, dcfg["train_split"])
    total_steps = steps * tr["epochs"]
    warmup = int(tr.get("warmup_frac", 0.05) * total_steps)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(warmup, 1) if s < warmup else
        0.5 * (1 + math.cos(math.pi * (s - warmup) / max(total_steps - warmup, 1))))
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(tr.get("precision", "fp32"))
    if amp_dtype is torch.float16 and device.type == "cpu":
        amp_dtype = torch.bfloat16  # fp16 autocast is a GPU feature; bf16 is the CPU equivalent
    loss_fn = nn.CrossEntropyLoss(label_smoothing=tr.get("label_smoothing", 0.0))
    tracker = Tracker(cfg["experiment"]["name"], out_dir, cfg.get("logging", {}).get("backend", "local"), cfg,
                      enabled=rank == 0)

    best, epoch_times, history = -1.0, [], []
    step = 0
    t_train = time.perf_counter()
    for epoch in range(tr["epochs"]):
        train_loader.dataset.set_epoch(epoch)
        steps = steps_per_epoch(train_loader, world, tr["batch_size"], manifest, dcfg["train_split"])
        ddp_model.train()
        t0 = time.perf_counter()
        seen, loss_sum = 0, 0.0
        for i, (x, y, _) in enumerate(train_loader):
            if i >= steps:
                break
            x, y = x.to(device), y.to(device)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                loss = loss_fn(ddp_model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if tr.get("grad_clip"):
                nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
            opt.step()
            sched.step()
            step += 1
            seen += len(y)
            loss_sum += loss.item() * len(y)
        ep_time = time.perf_counter() - t0
        epoch_times.append(ep_time)
        val_acc = distributed_accuracy(model, val_loader, device)
        rec = {"epoch": epoch + 1, "train_loss": round(loss_sum / max(seen, 1), 4), "val_accuracy": round(val_acc, 4),
               "epoch_seconds": round(ep_time, 2), "train_samples_per_s_global": round(seen * world / ep_time, 1)}
        history.append(rec)
        if rank == 0:
            tracker.log(step, **{k: v for k, v in rec.items() if k != "epoch"})
            print(f"[{cfg['experiment']['name']}] " + json.dumps(rec), flush=True)
            if val_acc > best:
                best = val_acc
                save_checkpoint(model, out_dir / "best.pt", {"config": cfg, "epoch": epoch + 1, "val_accuracy": val_acc})
    train_seconds = time.perf_counter() - t_train
    if world > 1:
        dist.barrier()

    result: dict[str, Any] = {}
    if rank == 0:
        load_checkpoint(model, out_dir / "best.pt")
        if mcfg.get("export_backbone"):
            bb = model.backbone
            preset = mcfg["checkpoint"].split(":", 1)[1] if mcfg["checkpoint"].startswith("random:") else None
            torch.save({"preset": preset, "backbone": bb.state_dict()}, mcfg["export_backbone"])
        model.eval()
        evals = {}
        for split in dcfg.get("eval_splits", ["test"]):
            pr = run_inference(model, stream_loader(shard_root, split, 256, dcfg["image_size"]))
            evals[split] = (evaluate_predictions(pr, len(classes), classes), pr["throughput_sps"])
        test_met, test_tps = evals.get("test", next(iter(evals.values())))
        runtime = {
            "world_size": world, "device": str(device), "train_seconds": round(train_seconds, 1),
            "mean_epoch_seconds": round(sum(epoch_times) / len(epoch_times), 2),
            "train_samples_per_s_global": round(sum(h["train_samples_per_s_global"] for h in history) / len(history), 1),
            "eval_throughput_sps": round(test_tps, 1), "peak_rss_mb_rank0": round(peak_rss_mb(), 1),
        }
        if device.type == "cuda":
            runtime["peak_gpu_memory_mb"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
        result = build_report(cfg["experiment"]["name"], mcfg["name"], dcfg["name"], mcfg["adaptation"],
                              str(out_dir / "best.pt"), test_met, runtime,
                              {"parameters": params, "best_val_accuracy": round(best, 4), "history": history,
                               "config": cfg})
        for split, (m, _) in evals.items():
            if split != "test":
                result[f"{split}_metrics"] = {k: round(m["overall"][k], 4) for k in ("accuracy", "f1")}
        save_json(result, out_dir / "report.json")
        tracker.close()
    if world > 1:
        dist.destroy_process_group()
    return result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. training.epochs=2")
    a = p.parse_args()
    overrides = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        try:
            overrides[k] = json.loads(v)
        except json.JSONDecodeError:
            overrides[k] = v
    train(load_config(a.config, overrides))


if __name__ == "__main__":
    main()
