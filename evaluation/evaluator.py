"""Evaluation framework (README §7). Inference and metric computation are separate steps:
``run_inference`` produces a predictions table; ``evaluate_predictions`` computes metrics
from it (so the same predictions can be re-scored, and ONNX/TensorRT outputs can be
scored with identical code)."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from common.utils import hardware_info, peak_rss_mb, save_json
from evaluation.metrics import classification_metrics, robustness_summary


@torch.inference_mode()
def run_inference(predict_fn: Callable[[torch.Tensor], torch.Tensor], loader) -> dict[str, Any]:
    """``predict_fn`` maps a float NCHW batch to logits (PyTorch model, ORT session, ...)."""
    preds, labels, conds, ids, conf = [], [], [], [], []
    t0 = time.perf_counter()
    n = 0
    for x, y, meta in loader:
        logits = predict_fn(x)
        logits = torch.as_tensor(np.asarray(logits)) if not isinstance(logits, torch.Tensor) else logits
        p = logits.float().softmax(-1)
        preds.append(p.argmax(-1).numpy())
        conf.append(p.max(-1).values.numpy())
        labels.append(y.numpy())
        conds += [m["condition"] for m in meta]
        ids += [m["sample_id"] for m in meta]
        n += len(y)
    secs = time.perf_counter() - t0
    return {"pred": np.concatenate(preds), "label": np.concatenate(labels), "confidence": np.concatenate(conf),
            "condition": np.array(conds), "sample_id": ids, "seconds": secs, "throughput_sps": n / secs}


def evaluate_predictions(pr: dict[str, Any], num_classes: int, class_names: list[str]) -> dict[str, Any]:
    overall = classification_metrics(pr["label"], pr["pred"], num_classes, class_names)
    per_cond = {}
    for c in sorted(set(pr["condition"])):
        m = pr["condition"] == c
        per_cond[c] = classification_metrics(pr["label"][m], pr["pred"][m], num_classes, class_names)
    out = {"overall": overall, "per_condition": {c: {k: v for k, v in m.items() if k != "confusion_matrix"}
                                                for c, m in per_cond.items()}}
    if "clear" in per_cond and len(per_cond) > 1:
        out["robustness"] = robustness_summary(per_cond)
    return out


def build_report(experiment: str, model: str, dataset: str, adaptation: str, checkpoint: str,
                 metrics: dict[str, Any], runtime: dict[str, Any], extra: dict[str, Any] | None = None) -> dict:
    """Structured report following README §7.4, populated from a real run."""
    o = metrics["overall"]
    return {
        "experiment": experiment, "model": model, "dataset": dataset, "adaptation": adaptation,
        "checkpoint": checkpoint,
        "metrics": {k: round(o[k], 4) for k in ("accuracy", "precision", "recall", "f1")},
        "per_condition": metrics.get("per_condition"), "robustness": metrics.get("robustness"),
        "runtime": runtime, "hardware": hardware_info(), **(extra or {}),
    }


def main() -> None:
    from data_engine.dataloaders.loaders import stream_loader
    from training.adaptation import apply_strategy
    from training.model import build_classifier, load_checkpoint

    p = argparse.ArgumentParser(description="Evaluate a trained checkpoint on the paired robustness test split")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--shards", default="data/shards")
    p.add_argument("--split", default="test")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    classes = json.loads((Path(a.shards) / "metadata" / "manifest.json").read_text())["classes"]
    model = build_classifier(cfg["model"]["checkpoint"], len(classes), cfg["model"].get("head", "linear"))
    model = apply_strategy(model, cfg["model"]["adaptation"], cfg["model"])
    load_checkpoint(model, a.checkpoint)
    model.eval()
    loader = stream_loader(a.shards, a.split, 128, cfg["dataset"]["image_size"])
    pr = run_inference(model, loader)
    met = evaluate_predictions(pr, len(classes), classes)
    rep = build_report(cfg["experiment"]["name"], cfg["model"]["name"], cfg["dataset"]["name"],
                       cfg["model"]["adaptation"], a.checkpoint, met,
                       {"throughput_sps": round(pr["throughput_sps"], 1), "peak_rss_mb": round(peak_rss_mb(), 1)})
    save_json(rep, a.out)
    print(json.dumps(rep["metrics"]))


if __name__ == "__main__":
    main()
