"""Task-specific metrics (README §7.2). Pure NumPy so they are easy to unit-test and are
kept separate from model inference."""
from __future__ import annotations

from typing import Any

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    cm = np.zeros((num_classes, num_classes), np.int64)
    np.add.at(cm, (np.asarray(y_true), np.asarray(y_pred)), 1)
    return cm


def classification_metrics(y_true, y_pred, num_classes: int, class_names: list[str] | None = None) -> dict[str, Any]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    cm = confusion_matrix(y_true, y_pred, num_classes)
    tp = np.diag(cm).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(cm.sum(0) > 0, tp / cm.sum(0), 0.0)
        rec = np.where(cm.sum(1) > 0, tp / cm.sum(1), 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    names = class_names or [str(i) for i in range(num_classes)]
    return {
        "accuracy": float(tp.sum() / max(len(y_true), 1)),
        "precision": float(prec.mean()),
        "recall": float(rec.mean()),
        "f1": float(f1.mean()),
        "per_class_f1": {n: round(float(v), 4) for n, v in zip(names, f1)},
        "confusion_matrix": cm.tolist(),
        "n": int(len(y_true)),
    }


def iou_dice(pred_mask: np.ndarray, gt_mask: np.ndarray) -> dict[str, float]:
    p, g = np.asarray(pred_mask, bool), np.asarray(gt_mask, bool)
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    s = p.sum() + g.sum()
    return {"iou": float(inter / union) if union else 1.0, "dice": float(2 * inter / s) if s else 1.0}


def mean_iou(pred: np.ndarray, gt: np.ndarray, num_classes: int, ignore_index: int = 255) -> float:
    valid = gt != ignore_index
    ious = []
    for c in range(num_classes):
        p, g = (pred == c) & valid, (gt == c) & valid
        union = (p | g).sum()
        if union:
            ious.append((p & g).sum() / union)
    return float(np.mean(ious)) if ious else 0.0


def recall_at_k(query_emb: np.ndarray, gallery_emb: np.ndarray, query_labels, gallery_labels,
                ks=(1, 5, 10), exclude_self: bool = False) -> dict[str, float]:
    q = query_emb / np.linalg.norm(query_emb, axis=1, keepdims=True)
    g = gallery_emb / np.linalg.norm(gallery_emb, axis=1, keepdims=True)
    sim = q @ g.T
    if exclude_self:
        np.fill_diagonal(sim, -np.inf)
    order = np.argsort(-sim, axis=1)
    hits = np.asarray(gallery_labels)[order] == np.asarray(query_labels)[:, None]
    return {f"recall@{k}": float(hits[:, :k].any(1).mean()) for k in ks}


def robustness_summary(per_condition: dict[str, dict[str, Any]], reference: str = "clear",
                       metric: str = "accuracy") -> dict[str, Any]:
    """Absolute and relative degradation vs the reference condition."""
    ref = per_condition[reference][metric]
    out = {}
    for cond, m in per_condition.items():
        out[cond] = {metric: round(m[metric], 4), "drop_abs": round(ref - m[metric], 4),
                     "drop_rel_pct": round(100 * (ref - m[metric]) / ref, 2) if ref else None}
    others = [v[metric] for k, v in per_condition.items() if k != reference]
    out["_mean_corrupted"] = round(float(np.mean(others)), 4) if others else None
    out["_worst_condition"] = min(per_condition, key=lambda k: per_condition[k][metric])
    return out
