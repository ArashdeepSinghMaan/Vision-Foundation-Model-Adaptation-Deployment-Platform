"""Common model interface (README §3.4).

Every model family implements ``VisionModel``. The interface is deliberately thin: each
family documents its own input/output contract through ``ModelContract`` so the serving
layer and tests can check shapes without knowing model internals.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class ModelContract:
    """Documented input/output contract for one model family."""

    family: str
    task: str
    inputs: dict[str, str]
    outputs: dict[str, str]
    image_size: int
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    notes: list[str] = field(default_factory=list)


class VisionModel(ABC):
    """Lifecycle: load -> preprocess -> forward -> postprocess, plus export."""

    contract: ModelContract

    def __init__(self, device: str = "cpu") -> None:
        self.device = torch.device(device)
        self.model: torch.nn.Module | None = None
        self.checkpoint: str | None = None
        self.pretrained = False

    @abstractmethod
    def load(self, checkpoint_path: str) -> "VisionModel":
        """Load weights. ``checkpoint_path`` is a Hugging Face id, a local directory,
        or ``random:<preset>`` to build the architecture with random weights (offline)."""

    @abstractmethod
    def preprocess(self, inputs: Any) -> dict[str, torch.Tensor]:
        ...

    @abstractmethod
    def forward(self, inputs: dict[str, torch.Tensor]) -> Any:
        ...

    @abstractmethod
    def postprocess(self, outputs: Any) -> dict[str, Any]:
        ...

    @abstractmethod
    def export(self, output_path: str) -> Path:
        ...

    # ------------------------------------------------------------------ helpers
    @torch.inference_mode()
    def predict(self, inputs: Any) -> dict[str, Any]:
        return self.postprocess(self.forward(self.preprocess(inputs)))

    def num_parameters(self) -> int:
        assert self.model is not None, "call load() first"
        return sum(p.numel() for p in self.model.parameters())

    def describe(self) -> dict[str, Any]:
        return {
            "family": self.contract.family,
            "task": self.contract.task,
            "checkpoint": self.checkpoint,
            "pretrained_weights": self.pretrained,
            "parameters": self.num_parameters() if self.model is not None else None,
            "contract": {"inputs": self.contract.inputs, "outputs": self.contract.outputs,
                         "image_size": self.contract.image_size, "notes": self.contract.notes},
        }


def images_to_tensor(images: list[np.ndarray] | np.ndarray, size: int,
                     mean=IMAGENET_MEAN, std=IMAGENET_STD) -> torch.Tensor:
    """RGB uint8 HWC image(s) -> normalised float NCHW tensor at ``size`` x ``size``."""
    import cv2

    if isinstance(images, np.ndarray) and images.ndim == 3:
        images = [images]
    batch = np.stack([cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA) for im in images])
    t = torch.from_numpy(batch).permute(0, 3, 1, 2).float().div_(255.0)
    m = torch.tensor(mean).view(1, 3, 1, 1)
    s = torch.tensor(std).view(1, 3, 1, 1)
    return (t - m) / s


def is_random_preset(checkpoint: str) -> bool:
    return checkpoint.startswith("random:")
