"""FastAPI gateway (README §9.2, §9.4).

Endpoints: GET /health, GET /models, POST /predict/classify, POST /predict/embed,
POST /predict/similarity, POST /predict/segment, GET /metrics.
Images are accepted as multipart file uploads only; URL ingestion is intentionally not
implemented (README §9.4 security note).

Run: VFP_SERVING_CONFIG=configs/deployment/serving.yaml uvicorn serving.api.app:app --port 8080
"""
from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from typing import Any

import cv2
import numpy as np
import yaml
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from monitoring.metrics.prom import LATENCY, REGISTRY, REQUESTS, STAGE_LATENCY, SystemSampler
from serving.routing.router import ModelRouter, preprocess_rgb

MAX_BYTES = int(os.environ.get("VFP_MAX_UPLOAD_BYTES", 10 * 2**20))
MAX_PIXELS = int(os.environ.get("VFP_MAX_PIXELS", 40_000_000))
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/tiff", "application/octet-stream"}


def _load_config() -> dict[str, Any]:
    path = os.environ.get("VFP_SERVING_CONFIG", "configs/deployment/serving.yaml")
    with open(path) as fh:
        return yaml.safe_load(fh)


@asynccontextmanager
async def lifespan(app: FastAPI):
    router = ModelRouter(app.state.config if hasattr(app.state, "config") else _load_config())
    router.load()
    await router.start()
    app.state.router = router
    app.state.started = time.time()
    SystemSampler().start()
    yield


app = FastAPI(title="Vision Foundation Model Serving Gateway", version="0.1.0", lifespan=lifespan)


async def decode_upload(file: UploadFile) -> np.ndarray:
    """Validate and decode an uploaded image into RGB uint8."""
    if file.content_type not in ALLOWED_TYPES:
        raise HTTPException(415, f"unsupported content type {file.content_type}")
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, f"image larger than {MAX_BYTES} bytes")
    if not data:
        raise HTTPException(400, "empty upload")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "could not decode image")
    if img.shape[0] * img.shape[1] > MAX_PIXELS or min(img.shape[:2]) < 8:
        raise HTTPException(400, f"image dimensions {img.shape[1]}x{img.shape[0]} out of range")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _resolve(request: Request, model: str | None, task: str):
    try:
        return request.app.state.router.resolve(model or None, task)
    except KeyError as e:
        raise HTTPException(404, str(e)) from None
    except ValueError as e:
        raise HTTPException(400, str(e)) from None


@app.middleware("http")
async def metrics_mw(request: Request, call_next):
    t0 = time.perf_counter()
    endpoint = request.url.path
    try:
        resp = await call_next(request)
        status = str(resp.status_code)
    except Exception:
        status = "500"
        raise
    finally:
        if endpoint.startswith("/predict"):
            model = request.query_params.get("model", "default")
            REQUESTS.labels(model, endpoint, status).inc()
            LATENCY.labels(model, endpoint).observe(time.perf_counter() - t0)
    return resp


@app.get("/health")
async def health(request: Request):
    r = request.app.state.router
    return {"status": "ok" if r.models else "degraded", "models_loaded": len(r.models),
            "uptime_s": round(time.time() - request.app.state.started, 1)}


@app.get("/models")
async def models(request: Request):
    return {"models": [m.describe() for m in request.app.state.router.models.values()]}


@app.post("/predict/classify")
async def classify(request: Request, file: UploadFile = File(...), model: str | None = None, top_k: int = 3):
    m = _resolve(request, model, "classify")
    img = await decode_upload(file)
    t = time.perf_counter()
    x = preprocess_rgb(img, m.image_size)
    STAGE_LATENCY.labels(m.name, "preprocess").observe(time.perf_counter() - t)
    out = await request.app.state.router.run_tensor(m, x)
    logits = out["logits"].astype(np.float64)
    p = np.exp(logits - logits.max())
    p /= p.sum()
    order = np.argsort(-p)[:max(1, min(top_k, len(p)))]
    names = m.classes or [str(i) for i in range(len(p))]
    return {"model": m.name, "version": m.version,
            "predictions": [{"label": names[i], "class_id": int(i), "score": round(float(p[i]), 5)} for i in order]}


@app.post("/predict/embed")
async def embed(request: Request, file: UploadFile = File(...), model: str | None = None):
    m = _resolve(request, model, "embed")
    img = await decode_upload(file)
    if m.backend == "pytorch":
        vec = m.impl.predict(img if m.impl.contract.family == "dinov2" else {"images": [img]})
        vec = (vec.get("embedding", vec.get("image_embeds")))[0].numpy()
    else:
        vec = (await request.app.state.router.run_tensor(m, preprocess_rgb(img, m.image_size)))["embedding"]
    return {"model": m.name, "dim": int(vec.shape[-1]), "embedding": [round(float(v), 6) for v in vec]}


@app.post("/predict/similarity")
async def similarity(request: Request, file: UploadFile = File(...), texts: str = Form(...),
                     model: str | None = None):
    """``texts``: JSON list of strings, e.g. '["a road in fog", "a road at night"]'."""
    m = _resolve(request, model, "similarity")
    try:
        labels = json.loads(texts)
        assert isinstance(labels, list) and labels and all(isinstance(t, str) for t in labels) and len(labels) <= 64
    except Exception:
        raise HTTPException(400, "texts must be a JSON list of 1-64 strings") from None
    img = await decode_upload(file)
    out = m.impl.predict({"images": [img], "texts": labels})
    probs = out["probs"][0].tolist()
    sims = out["logits_per_image"][0].tolist()
    return {"model": m.name, "pretrained_weights": m.impl.pretrained,
            "results": sorted([{"text": t, "logit": round(s, 4), "prob": round(p, 5)}
                               for t, s, p in zip(labels, sims, probs)], key=lambda r: -r["prob"])}


@app.post("/predict/segment")
async def segment(request: Request, file: UploadFile = File(...), points: str | None = Form(None),
                  point_labels: str | None = Form(None), box: str | None = Form(None), model: str | None = None):
    m = _resolve(request, model, "segment")
    img = await decode_upload(file)
    try:
        prompt = {"image": img, "points": json.loads(points) if points else None,
                  "point_labels": json.loads(point_labels) if point_labels else None,
                  "box": json.loads(box) if box else None}
    except json.JSONDecodeError:
        raise HTTPException(400, "points/point_labels/box must be JSON") from None
    if prompt["points"] is None and prompt["box"] is None:
        raise HTTPException(400, "provide points or box")
    out = m.impl.predict(prompt)
    best = int(out["iou_scores"].argmax())
    mask = out["masks"][best].numpy().astype(np.uint8)
    ys, xs = np.nonzero(mask)
    return {"model": m.name, "pretrained_weights": m.impl.pretrained, "num_masks": int(out["masks"].shape[0]),
            "best_mask": {"index": best, "predicted_iou": round(float(out["iou_scores"][best]), 4),
                          "area_px": int(mask.sum()),
                          "bbox": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())] if len(xs) else None,
                          "rle": _rle(mask)}}


def _rle(mask: np.ndarray) -> dict[str, Any]:
    flat = mask.flatten(order="F")
    changes = np.flatnonzero(np.diff(np.concatenate([[0], flat, [0]])))
    return {"size": list(mask.shape), "counts": np.diff(np.concatenate([[0], changes])).tolist()}


@app.get("/metrics")
async def metrics():
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    return JSONResponse({"detail": f"internal error: {type(exc).__name__}"}, status_code=500)
