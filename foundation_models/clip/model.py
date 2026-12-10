"""CLIP integration via Hugging Face ``transformers``.

Checkpoints: ``openai/clip-vit-base-patch32`` (needs huggingface.co), a local directory,
or ``random:tiny`` (random-init architecture for offline contract tests; it has no
meaningful zero-shot ability and uses a byte-level stand-in tokenizer).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import CLIPConfig, CLIPModel

from foundation_models.base import ModelContract, VisionModel, images_to_tensor, is_random_preset

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

PRESETS = {
    "tiny": dict(
        text_config=dict(hidden_size=128, intermediate_size=512, num_hidden_layers=2, num_attention_heads=2,
                         vocab_size=259, max_position_embeddings=77, bos_token_id=256, eos_token_id=257,
                         pad_token_id=258),
        vision_config=dict(hidden_size=128, intermediate_size=512, num_hidden_layers=2, num_attention_heads=2,
                           image_size=64, patch_size=16),
        projection_dim=64,
    )
}


class ByteTokenizer:
    """Offline stand-in tokenizer (UTF-8 bytes). Only for random-preset contract tests."""

    bos, eos, pad = 256, 257, 258

    def __call__(self, texts: list[str], max_length: int = 32) -> dict[str, torch.Tensor]:
        ids = np.full((len(texts), max_length), self.pad, dtype=np.int64)
        mask = np.zeros_like(ids)
        for i, t in enumerate(texts):
            toks = [self.bos] + list(t.encode()[: max_length - 2]) + [self.eos]
            ids[i, : len(toks)] = toks
            mask[i, : len(toks)] = 1
        return {"input_ids": torch.from_numpy(ids), "attention_mask": torch.from_numpy(mask)}


class CLIP(VisionModel):
    contract = ModelContract(
        family="clip",
        task="image_text_similarity",
        inputs={"pixel_values": "float32[N,3,S,S], CLIP-normalised RGB", "texts": "list[str] of length T"},
        outputs={"image_embeds": "float32[N,E] (L2-normalised)", "text_embeds": "float32[T,E] (L2-normalised)",
                 "logits_per_image": "float32[N,T]", "probs": "float32[N,T] softmax over texts"},
        image_size=224, mean=CLIP_MEAN, std=CLIP_STD,
        notes=["Zero-shot classification: texts are prompts such as 'a photo of a {class} road in fog'."],
    )

    def load(self, checkpoint_path: str) -> "CLIP":
        if is_random_preset(checkpoint_path):
            self.model = CLIPModel(CLIPConfig(**PRESETS[checkpoint_path.split(":", 1)[1]]))
            self.tokenizer = ByteTokenizer()
            self.pretrained = False
        else:
            from transformers import CLIPTokenizerFast

            self.model = CLIPModel.from_pretrained(checkpoint_path)
            self.tokenizer = CLIPTokenizerFast.from_pretrained(checkpoint_path)
            self.pretrained = True
        self.model.eval().to(self.device)
        self.checkpoint = checkpoint_path
        self.contract.image_size = self.model.config.vision_config.image_size
        return self

    def preprocess(self, inputs: dict[str, Any]) -> dict[str, torch.Tensor]:
        out = {"pixel_values": images_to_tensor(inputs["images"], self.contract.image_size, CLIP_MEAN, CLIP_STD)}
        if inputs.get("texts"):
            if isinstance(self.tokenizer, ByteTokenizer):
                out.update(self.tokenizer(inputs["texts"]))
            else:
                out.update(self.tokenizer(inputs["texts"], padding=True, return_tensors="pt"))
        return {k: v.to(self.device) for k, v in out.items()}

    def forward(self, inputs: dict[str, torch.Tensor]) -> Any:
        assert self.model is not None
        if "input_ids" in inputs:
            return self.model(**inputs)
        return {"image_embeds": self.model.get_image_features(pixel_values=inputs["pixel_values"])}

    def postprocess(self, outputs: Any) -> dict[str, Any]:
        if outputs.get("logits_per_image") is None:  # image-only path (ModelOutput is also a dict)
            emb = outputs["image_embeds"]
            emb = emb if isinstance(emb, torch.Tensor) else emb.pooler_output
            return {"image_embeds": torch.nn.functional.normalize(emb, dim=-1)}
        return {"image_embeds": outputs.image_embeds, "text_embeds": outputs.text_embeds,
                "logits_per_image": outputs.logits_per_image,
                "probs": outputs.logits_per_image.softmax(dim=-1)}

    def export(self, output_path: str) -> Path:
        from optimization.onnx.export import export_onnx

        class ImageEncoder(torch.nn.Module):
            def __init__(self, m: CLIPModel) -> None:
                super().__init__()
                self.m = m

            def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
                out = self.m.get_image_features(pixel_values=pixel_values)
                out = out if isinstance(out, torch.Tensor) else out.pooler_output
                return torch.nn.functional.normalize(out, dim=-1)

        s = self.contract.image_size
        return export_onnx(ImageEncoder(self.model).eval(), torch.randn(1, 3, s, s), output_path,
                           input_names=["pixel_values"], output_names=["image_embeds"])
