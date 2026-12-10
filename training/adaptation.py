"""Adaptation strategies A-E (README §6.2)."""
from __future__ import annotations

from typing import Any

from torch import nn

from training.model import TerrainClassifier

STRATEGIES = ("frozen", "linear", "partial", "full", "lora")


def apply_strategy(model: TerrainClassifier, strategy: str, cfg: dict[str, Any] | None = None) -> nn.Module:
    cfg = cfg or {}
    bb = model.backbone
    if strategy in ("frozen", "linear"):
        # A: frozen backbone + (MLP) head; B: frozen backbone + linear head.
        for p in bb.parameters():
            p.requires_grad = False
        model.freeze_backbone_compute = True
    elif strategy == "partial":
        # C: unfreeze the last k transformer blocks and the final norm.
        k = cfg.get("unfreeze_last_blocks", 2)
        for p in bb.parameters():
            p.requires_grad = False
        for blk in bb.encoder.layer[-k:]:
            for p in blk.parameters():
                p.requires_grad = True
        for p in bb.layernorm.parameters():
            p.requires_grad = True
    elif strategy == "full":
        for p in bb.parameters():
            p.requires_grad = True
    elif strategy == "lora":
        # E: freeze original weights, inject low-rank adapters into attention projections.
        from peft import LoraConfig, get_peft_model

        targets = cfg.get("lora_targets", "auto")
        if targets == "auto":  # attention Q/V projections; names differ across transformers versions
            names = {n.rsplit(".", 1)[-1] for n, _ in bb.named_modules()}
            targets = ["q_proj", "v_proj"] if "q_proj" in names else ["query", "value"]
        lcfg = LoraConfig(r=cfg.get("lora_rank", 8), lora_alpha=cfg.get("lora_alpha", 16),
                          lora_dropout=cfg.get("lora_dropout", 0.05), target_modules=targets, bias="none")
        model.backbone = get_peft_model(bb, lcfg)
    else:
        raise ValueError(f"unknown strategy '{strategy}', choose from {STRATEGIES}")
    for p in model.head.parameters():
        p.requires_grad = True
    return model


def parameter_report(model: nn.Module) -> dict[str, Any]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # A "layer" = a leaf module that owns at least one trainable parameter.
    layers = sum(1 for m in model.modules()
                 if not list(m.children()) and any(p.requires_grad for p in m.parameters(recurse=False)))
    return {"total_parameters": total, "trainable_parameters": trainable,
            "trainable_pct": round(100 * trainable / total, 3), "trainable_layers": layers}
