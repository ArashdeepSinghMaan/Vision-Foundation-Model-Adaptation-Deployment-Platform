"""FastAPI gateway end-to-end with a real ONNX model, plus CLIP/SAM routes on random weights."""
import json

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from optimization.onnx.export import export_onnx
from optimization.onnx.export_classifier import ServingWrapper
from training.model import build_classifier


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    d = tmp_path_factory.mktemp("serve")
    w = ServingWrapper(build_classifier("random:tiny", 5).eval()).eval()
    export_onnx(w, torch.randn(1, 3, 64, 64), d / "m.onnx", ["pixel_values"], ["logits", "embedding"])
    (d / "classes.json").write_text(json.dumps(["asphalt", "gravel", "grass", "sand", "rocky"]))
    cfg = {"models": {
        "terrain_vit": {"backend": "onnxruntime", "path": str(d / "m.onnx"), "tasks": ["classify", "embed"],
                        "image_size": 64, "classes_file": str(d / "classes.json"),
                        "dynamic_batching": {"max_batch": 8, "max_delay_ms": 2}},
        "clip": {"backend": "pytorch", "family": "clip", "checkpoint": "random:tiny", "tasks": ["similarity", "embed"]},
        "sam": {"backend": "pytorch", "family": "sam", "checkpoint": "random:tiny", "tasks": ["segment"]},
    }}
    from serving.api.app import app

    app.state.config = cfg
    with TestClient(app) as c:
        yield c


def _jpeg(h=80, w=80):
    ok, buf = cv2.imencode(".jpg", (np.random.default_rng(0).random((h, w, 3)) * 255).astype(np.uint8))
    return buf.tobytes()


def test_health_and_models(client):
    assert client.get("/health").json()["models_loaded"] == 3
    names = {m["name"] for m in client.get("/models").json()["models"]}
    assert names == {"terrain_vit", "clip", "sam"}


def test_classify(client):
    r = client.post("/predict/classify?model=terrain_vit&top_k=2", files={"file": ("a.jpg", _jpeg(), "image/jpeg")})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == 2 and preds[0]["score"] >= preds[1]["score"]


def test_embed(client):
    r = client.post("/predict/embed?model=terrain_vit", files={"file": ("a.jpg", _jpeg(), "image/jpeg")})
    assert r.json()["dim"] == 384


def test_similarity_and_segment(client):
    r = client.post("/predict/similarity?model=clip", files={"file": ("a.jpg", _jpeg(), "image/jpeg")},
                    data={"texts": json.dumps(["fog", "night"])})
    assert r.status_code == 200 and abs(sum(x["prob"] for x in r.json()["results"]) - 1) < 1e-3
    r = client.post("/predict/segment?model=sam", files={"file": ("a.jpg", _jpeg(60, 90), "image/jpeg")},
                    data={"box": json.dumps([5, 5, 50, 40])})
    assert r.status_code == 200 and r.json()["best_mask"]["rle"]["size"] == [60, 90]


def test_input_validation(client):
    assert client.post("/predict/classify", files={"file": ("a.jpg", b"notanimage", "image/jpeg")}).status_code == 400
    assert client.post("/predict/classify", files={"file": ("a.gif", _jpeg(), "image/gif")}).status_code == 415
    assert client.post("/predict/classify?model=nope", files={"file": ("a.jpg", _jpeg(), "image/jpeg")}).status_code == 404
    assert client.post("/predict/segment?model=terrain_vit", files={"file": ("a.jpg", _jpeg(), "image/jpeg")}).status_code == 400


def test_concurrent_requests_are_batched(client):
    import concurrent.futures as cf

    with cf.ThreadPoolExecutor(16) as ex:
        codes = list(ex.map(lambda _: client.post("/predict/classify?model=terrain_vit",
                                                  files={"file": ("a.jpg", _jpeg(), "image/jpeg")}).status_code,
                            range(48)))
    assert codes == [200] * 48
    metrics = client.get("/metrics").text
    assert 'vfp_batch_size_count{model="terrain_vit"}' in metrics
    assert "vfp_request_latency_seconds_bucket" in metrics
