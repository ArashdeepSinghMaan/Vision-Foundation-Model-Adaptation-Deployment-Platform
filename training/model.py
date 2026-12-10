"""Backbone + task head used by every adaptation strategy."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from foundation_models.dinov2.model import build_dinov2_backbone


class TerrainClassifier(nn.Module):
    """DINOv2-style backbone; feature = concat(CLS, mean patch token) -> head."""

    def __init__(self, backbone: nn.Module, num_classes: int, head: str = "linear", hidden: int = 256) -> None:
        super().__init__()
        self.backbone = backbone
        dim = 2 * backbone.config.hidden_size
        if head == "linear":
            self.head: nn.Module = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, num_classes))
        elif head == "mlp":
            self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(0.1),
                                      nn.Linear(hidden, num_classes))
        else:
            raise ValueError(head)
        self.freeze_backbone_compute = False

    def features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        h = self.backbone(pixel_values=pixel_values).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=-1)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.freeze_backbone_compute:
            with torch.no_grad():
                f = self.features(pixel_values)
        else:
            f = self.features(pixel_values)
        return self.head(f)


def build_classifier(checkpoint: str, num_classes: int, head: str = "linear") -> TerrainClassifier:
    """``checkpoint``: ``random:<preset>``, a HF id/dir, or a ``.pt`` proxy-backbone file
    written by ``training/pretrain_proxy.py``."""
    if checkpoint.endswith(".pt"):
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        backbone, _ = build_dinov2_backbone(f"random:{state['preset']}")
        backbone.load_state_dict(state["backbone"])
    else:
        backbone, _ = build_dinov2_backbone(checkpoint)
    return TerrainClassifier(backbone, num_classes, head)


def save_checkpoint(model: nn.Module, path: str | Path, extra: dict[str, Any] | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = model.module if hasattr(model, "module") else model
    torch.save({"model": m.state_dict(), **(extra or {})}, path)
    return path


def load_checkpoint(model: nn.Module, path: str | Path) -> dict[str, Any]:
    state = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(state["model"])
    return state
