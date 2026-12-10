"""Segment Anything (SAM) integration via Hugging Face ``transformers``.

Checkpoints: ``facebook/sam-vit-base`` (needs huggingface.co), a local directory, or
``random:tiny`` (random-init architecture for offline contract and latency-shape tests).
Prompts: points ``[[x, y], ...]`` with labels (1 = foreground, 0 = background) or a box
``[x0, y0, x1, y1]`` in input-image pixel coordinates.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import SamConfig, SamModel

from foundation_models.base import ModelContract, VisionModel, images_to_tensor, is_random_preset

PRESETS = {
    "tiny": dict(
        vision_config=dict(hidden_size=96, num_hidden_layers=2, num_attention_heads=2, image_size=256,
                           patch_size=16, output_channels=64, mlp_dim=384, global_attn_indexes=[1], num_pos_feats=32,
                           window_size=4),
        prompt_encoder_config=dict(hidden_size=64, image_size=256, patch_size=16, mask_input_channels=8),
        mask_decoder_config=dict(hidden_size=64, num_hidden_layers=2, num_attention_heads=2, mlp_dim=256,
                                 iou_head_hidden_dim=64),
    )
}


class SAM(VisionModel):
    contract = ModelContract(
        family="sam",
        task="promptable_segmentation",
        inputs={"image": "uint8[H,W,3] RGB", "points": "optional float[P,2] (x,y) pixels",
                "point_labels": "optional int[P] 1=fg 0=bg", "box": "optional float[4] x0,y0,x1,y1 pixels"},
        outputs={"masks": "bool[M,H,W] at input resolution", "iou_scores": "float32[M] predicted mask quality"},
        image_size=1024,
        notes=["Image is resized (square) to the encoder size; prompts are rescaled accordingly.",
               "The image embedding can be cached and reused across prompts for the same image."],
    )

    def load(self, checkpoint_path: str) -> "SAM":
        if is_random_preset(checkpoint_path):
            self.model = SamModel(SamConfig(**PRESETS[checkpoint_path.split(":", 1)[1]]))
            self.pretrained = False
        else:
            self.model = SamModel.from_pretrained(checkpoint_path)
            self.pretrained = True
        self.model.eval().to(self.device)
        self.checkpoint = checkpoint_path
        self.contract.image_size = self.model.config.vision_config.image_size
        return self

    def preprocess(self, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        image: np.ndarray = inputs["image"]
        h, w = image.shape[:2]
        s = self.contract.image_size
        scale = np.array([s / w, s / h], dtype=np.float32)
        out: dict[str, torch.Tensor] = {"pixel_values": images_to_tensor(image, s),
                                        "orig_size": torch.tensor([h, w])}
        if inputs.get("points") is not None:
            pts = np.asarray(inputs["points"], dtype=np.float32) * scale
            labels = np.asarray(inputs.get("point_labels", [1] * len(pts)), dtype=np.int64)
            out["input_points"] = torch.from_numpy(pts)[None, None]          # [B, 1, P, 2]
            out["input_labels"] = torch.from_numpy(labels)[None, None]       # [B, 1, P]
        if inputs.get("box") is not None:
            box = np.asarray(inputs["box"], dtype=np.float32).reshape(2, 2) * scale
            out["input_boxes"] = torch.from_numpy(box.reshape(1, 1, 4))      # [B, 1, 4]
        return {k: v.to(self.device) for k, v in out.items()}

    def forward(self, inputs: dict[str, torch.Tensor]) -> Any:
        assert self.model is not None
        kwargs = {k: v for k, v in inputs.items() if k != "orig_size"}
        out = self.model(**kwargs, multimask_output=True)
        return {"pred_masks": out.pred_masks, "iou_scores": out.iou_scores, "orig_size": inputs["orig_size"]}

    def postprocess(self, outputs: Any) -> dict[str, Any]:
        h, w = (int(x) for x in outputs["orig_size"])
        logits = outputs["pred_masks"][0, 0]                                 # [M, h', w']
        masks = torch.nn.functional.interpolate(logits[None], size=(h, w), mode="bilinear",
                                                align_corners=False)[0] > 0
        return {"masks": masks, "iou_scores": outputs["iou_scores"][0, 0]}

    def export(self, output_path: str) -> Path:
        """Export the image encoder (the expensive, prompt-independent part)."""
        from optimization.onnx.export import export_onnx

        class Encoder(torch.nn.Module):
            def __init__(self, m: SamModel) -> None:
                super().__init__()
                self.m = m

            def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
                return self.m.get_image_embeddings(pixel_values)

        s = self.contract.image_size
        return export_onnx(Encoder(self.model).eval(), torch.randn(1, 3, s, s), output_path,
                           input_names=["pixel_values"], output_names=["image_embeddings"])
