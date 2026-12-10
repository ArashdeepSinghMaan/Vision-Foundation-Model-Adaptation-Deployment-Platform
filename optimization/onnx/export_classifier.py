"""Export a trained classifier checkpoint to ONNX (logits + embedding outputs) and
validate numerical consistency against PyTorch (README §8.2)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

from common.utils import save_json
from optimization.onnx.export import export_onnx, validate_consistency
from training.adaptation import apply_strategy
from training.model import build_classifier, load_checkpoint


class ServingWrapper(nn.Module):
    """Returns (logits, embedding) so one artefact serves /classify and /embed."""

    def __init__(self, model) -> None:
        super().__init__()
        self.model = model

    def forward(self, pixel_values: torch.Tensor):
        f = self.model.features(pixel_values)
        return self.model.head(f), f


def load_trained(checkpoint: str | Path) -> tuple[nn.Module, dict]:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = state["config"]
    classes = 5 if "num_classes" not in cfg.get("dataset", {}) else cfg["dataset"]["num_classes"]
    shards = Path(cfg["dataset"].get("shards", "data/shards")) / "metadata" / "manifest.json"
    if shards.exists():
        classes = len(json.loads(shards.read_text())["classes"])
    model = build_classifier(cfg["model"]["checkpoint"], classes, cfg["model"].get("head", "linear"))
    model = apply_strategy(model, cfg["model"]["adaptation"], cfg["model"])
    load_checkpoint(model, checkpoint)
    if cfg["model"]["adaptation"] == "lora":
        model.backbone = model.backbone.merge_and_unload()  # fold adapters into the base weights
    model.freeze_backbone_compute = False
    return model.eval(), cfg


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", default="results/optimization/terrain_vit_fp32.onnx")
    p.add_argument("--report", default="results/optimization/export_consistency.json")
    a = p.parse_args()
    model, cfg = load_trained(a.checkpoint)
    wrapper = ServingWrapper(model).eval()
    s = cfg["dataset"]["image_size"]
    export_onnx(wrapper, torch.randn(1, 3, s, s), a.output, ["pixel_values"], ["logits", "embedding"])
    torch.manual_seed(0)
    checks = {}
    for bs in (1, 8, 64):
        x = torch.randn(bs, 3, s, s)
        checks[f"batch_{bs}"] = {"logits": validate_consistency(wrapper, a.output, x, atol=1e-4, output_index=0),
                                 "embedding": validate_consistency(wrapper, a.output, x, atol=1e-4, output_index=1)}
    rep = {"checkpoint": a.checkpoint, "onnx": a.output, "opset": 17, "dynamic_batch": True,
           "onnx_bytes": Path(a.output).stat().st_size, "consistency": checks,
           "all_passed": all(c[k]["passed"] for c in checks.values() for k in c)}
    save_json(rep, a.report)
    print(json.dumps({k: v for k, v in rep.items() if k != "consistency"}, indent=2))


if __name__ == "__main__":
    main()
