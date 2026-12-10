"""Dataset -> DataLoader -> model -> evaluator, and PyTorch -> ONNX consistency."""
import json

import numpy as np
import torch

from data_engine.dataloaders.loaders import stream_loader
from evaluation.evaluator import evaluate_predictions, run_inference
from optimization.onnx.export import export_onnx, validate_consistency
from optimization.onnx.export_classifier import ServingWrapper
from training.adaptation import apply_strategy
from training.model import build_classifier


def test_dataset_to_evaluator(tiny_dataset):
    classes = json.loads((tiny_dataset["shards"] / "metadata" / "manifest.json").read_text())["classes"]
    model = apply_strategy(build_classifier("random:tiny", len(classes)), "linear").eval()
    pr = run_inference(model, stream_loader(tiny_dataset["shards"], "test", 16, 64))
    met = evaluate_predictions(pr, len(classes), classes)
    assert met["overall"]["n"] == 70                        # 10 scenes x 7 conditions
    assert set(met["per_condition"]) == {"clear", "night", "fog", "rain", "low_contrast", "motion_blur", "noise"}
    assert "robustness" in met


def test_short_training_step_reduces_loss(tiny_dataset):
    torch.manual_seed(0)
    model = apply_strategy(build_classifier("random:tiny", 5), "full")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x, y, _ = next(iter(stream_loader(tiny_dataset["shards"], "train", 32, 64)))
    losses = []
    for _ in range(15):
        loss = torch.nn.functional.cross_entropy(model(x), y)
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * 0.5


def test_onnx_export_consistency(tmp_path):
    model = apply_strategy(build_classifier("random:tiny", 5), "lora").eval()
    model.backbone = model.backbone.merge_and_unload()
    w = ServingWrapper(model).eval()
    path = export_onnx(w, torch.randn(1, 3, 64, 64), tmp_path / "m.onnx", ["pixel_values"], ["logits", "embedding"])
    for bs in (1, 5):
        r = validate_consistency(w, path, torch.randn(bs, 3, 64, 64), atol=1e-4)
        assert r["passed"], r


def test_onnx_int8_dynamic_runs(tmp_path):
    from optimization.onnx.export import ort_session
    from optimization.quantization.convert import to_int8_dynamic

    w = ServingWrapper(build_classifier("random:tiny", 5).eval()).eval()
    src = export_onnx(w, torch.randn(1, 3, 64, 64), tmp_path / "m_fp32.onnx", ["pixel_values"], ["logits", "embedding"])
    dst = to_int8_dynamic(src, tmp_path / "m_int8.onnx")
    assert dst.stat().st_size < src.stat().st_size / 2
    out = ort_session(dst).run(["logits"], {"pixel_values": np.random.randn(2, 3, 64, 64).astype(np.float32)})[0]
    assert out.shape == (2, 5)
