"""DINOv2 integration via Hugging Face ``transformers``.

Checkpoints:
  * ``facebook/dinov2-small`` / ``-base`` / ``-large`` / ``-giant`` (needs huggingface.co)
  * a local directory saved with ``save_pretrained``
  * ``random:tiny`` - DINOv2 architecture at ViT-Tiny scale, random init (offline/CI)
  * ``random:small`` - DINOv2-S/14 architecture, random init
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import Dinov2Config, Dinov2Model

from foundation_models.base import ModelContract, VisionModel, images_to_tensor, is_random_preset

PRESETS: dict[str, dict[str, Any]] = {
    # ViT-Tiny scale, 64x64 input, patch 8 -> 64 tokens. Used for CPU experiments.
    "tiny": dict(hidden_size=192, num_hidden_layers=6, num_attention_heads=3, intermediate_size=768,
                 patch_size=8, image_size=64),
    # Same shape as facebook/dinov2-small (ViT-S/14).
    "small": dict(hidden_size=384, num_hidden_layers=12, num_attention_heads=6, intermediate_size=1536,
                  patch_size=14, image_size=518),
}


def build_dinov2_backbone(checkpoint: str) -> tuple[Dinov2Model, bool]:
    """Return (backbone, has_pretrained_weights)."""
    if is_random_preset(checkpoint):
        preset = checkpoint.split(":", 1)[1]
        return Dinov2Model(Dinov2Config(**PRESETS[preset])), False
    return Dinov2Model.from_pretrained(checkpoint), True


class DINOv2(VisionModel):
    contract = ModelContract(
        family="dinov2",
        task="feature_extraction",
        inputs={"pixel_values": "float32[N,3,S,S], ImageNet-normalised RGB"},
        outputs={"cls_embedding": "float32[N,D]", "patch_tokens": "float32[N,(S/p)^2,D]",
                 "embedding": "float32[N,2D] = concat(CLS, mean(patch_tokens))"},
        image_size=224,
        notes=["S must be a multiple of patch size; position embeddings are interpolated.",
               "Official checkpoints use patch 14; 224 or 518 are typical resolutions."],
    )

    def load(self, checkpoint_path: str) -> "DINOv2":
        self.model, self.pretrained = build_dinov2_backbone(checkpoint_path)
        self.model.eval().to(self.device)
        self.checkpoint = checkpoint_path
        cfg = self.model.config
        self.contract.image_size = cfg.image_size if cfg.image_size <= 224 else 224
        if cfg.image_size % cfg.patch_size:
            self.contract.image_size = (self.contract.image_size // cfg.patch_size) * cfg.patch_size
        return self

    def preprocess(self, inputs: np.ndarray | list[np.ndarray]) -> dict[str, torch.Tensor]:
        return {"pixel_values": images_to_tensor(inputs, self.contract.image_size).to(self.device)}

    def forward(self, inputs: dict[str, torch.Tensor]) -> Any:
        assert self.model is not None
        return self.model(pixel_values=inputs["pixel_values"])

    def postprocess(self, outputs: Any) -> dict[str, Any]:
        tokens = outputs.last_hidden_state
        cls, patches = tokens[:, 0], tokens[:, 1:]
        return {"cls_embedding": cls, "patch_tokens": patches,
                "embedding": torch.cat([cls, patches.mean(1)], dim=-1)}

    def export(self, output_path: str) -> Path:
        from optimization.onnx.export import export_onnx

        wrapper = _EmbeddingWrapper(self.model).eval()
        dummy = torch.randn(1, 3, self.contract.image_size, self.contract.image_size)
        return export_onnx(wrapper, dummy, output_path, input_names=["pixel_values"],
                           output_names=["embedding"])


class _EmbeddingWrapper(torch.nn.Module):
    def __init__(self, backbone: Dinov2Model) -> None:
        super().__init__()
        self.backbone = backbone

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        h = self.backbone(pixel_values=pixel_values).last_hidden_state
        return torch.cat([h[:, 0], h[:, 1:].mean(1)], dim=-1)
