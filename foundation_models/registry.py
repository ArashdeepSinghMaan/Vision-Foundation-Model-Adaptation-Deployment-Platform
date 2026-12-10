"""Model registry: name -> implementation, plus checkpoint/config bookkeeping."""
from __future__ import annotations

from foundation_models.base import VisionModel
from foundation_models.clip.model import CLIP
from foundation_models.dinov2.model import DINOv2
from foundation_models.sam.model import SAM

MODEL_REGISTRY: dict[str, type[VisionModel]] = {"dinov2": DINOv2, "clip": CLIP, "sam": SAM}

DEFAULT_CHECKPOINTS = {
    "dinov2": "facebook/dinov2-small",
    "clip": "openai/clip-vit-base-patch32",
    "sam": "facebook/sam-vit-base",
}


def build_model(name: str, checkpoint: str | None = None, device: str = "cpu") -> VisionModel:
    if name not in MODEL_REGISTRY:
        raise KeyError(f"unknown model '{name}', choose from {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](device=device).load(checkpoint or DEFAULT_CHECKPOINTS[name])
