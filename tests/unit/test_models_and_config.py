import numpy as np
import pytest
import torch

from common.utils import load_config, validate_config
from foundation_models.registry import build_model
from training.adaptation import STRATEGIES, apply_strategy, parameter_report
from training.model import build_classifier, load_checkpoint, save_checkpoint

IMG = (np.random.default_rng(0).random((48, 64, 3)) * 255).astype(np.uint8)


def test_dinov2_contract():
    m = build_model("dinov2", "random:tiny")
    out = m.predict(IMG)
    d = m.model.config.hidden_size
    assert out["cls_embedding"].shape == (1, d) and out["embedding"].shape == (1, 2 * d)
    assert out["patch_tokens"].shape == (1, (64 // 8) ** 2, d)


def test_clip_contract():
    m = build_model("clip", "random:tiny")
    out = m.predict({"images": [IMG, IMG], "texts": ["fog", "rain", "night"]})
    assert out["probs"].shape == (2, 3)
    assert torch.allclose(out["probs"].sum(-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(out["image_embeds"].norm(dim=-1), torch.ones(2), atol=1e-4)


def test_sam_contract_points_and_box():
    m = build_model("sam", "random:tiny")
    for prompt in ({"points": [[10, 20]], "point_labels": [1]}, {"box": [5, 5, 40, 30]}):
        out = m.predict({"image": IMG, **prompt})
        assert out["masks"].shape[1:] == IMG.shape[:2] and out["masks"].dtype == torch.bool
        assert out["iou_scores"].shape[0] == out["masks"].shape[0]


def test_unknown_model():
    with pytest.raises(KeyError):
        build_model("yolo", "random:tiny")


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_strategies_trainable_params(strategy):
    m = apply_strategy(build_classifier("random:tiny", 5, "mlp" if strategy == "frozen" else "linear"), strategy)
    r = parameter_report(m)
    head = sum(p.numel() for p in m.head.parameters())
    if strategy in ("frozen", "linear"):
        assert r["trainable_parameters"] == head
    elif strategy == "full":
        assert r["trainable_parameters"] == r["total_parameters"]
    else:
        assert head < r["trainable_parameters"] < r["total_parameters"]
    out = m(torch.randn(2, 3, 64, 64))
    out.sum().backward()
    assert out.shape == (2, 5)


def test_lora_only_adapters_get_grads():
    m = apply_strategy(build_classifier("random:tiny", 5), "lora")
    m(torch.randn(2, 3, 64, 64)).sum().backward()
    for n, p in m.backbone.named_parameters():
        assert (p.grad is not None) == ("lora_" in n), n


def test_checkpoint_roundtrip(tmp_path):
    m = build_classifier("random:tiny", 5)
    save_checkpoint(m, tmp_path / "c.pt", {"config": {"x": 1}})
    m2 = build_classifier("random:tiny", 5)
    state = load_checkpoint(m2, tmp_path / "c.pt")
    assert state["config"] == {"x": 1}
    x = torch.randn(1, 3, 64, 64)
    assert torch.equal(m.eval()(x), m2.eval()(x))


def test_config_parsing_and_validation(tmp_path):
    cfg = load_config("configs/training/lora.yaml", {"training.epochs": 2})
    assert cfg["training"]["epochs"] == 2 and cfg["model"]["adaptation"] == "lora"
    bad = {"experiment": {"name": "x", "seed": 1}, "model": {"name": "d"},
           "training": {"epochs": 1, "batch_size": 0, "learning_rate": 1e-3}}
    with pytest.raises(ValueError):
        validate_config(bad)
