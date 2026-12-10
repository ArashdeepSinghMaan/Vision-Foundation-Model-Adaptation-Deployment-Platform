"""Model router and inference backends.

Backends
  onnxruntime : local ONNX Runtime session (CPU or CUDA EP), optional dynamic batching
  triton      : NVIDIA Triton Inference Server over HTTP (tritonclient)
  pytorch     : registered foundation model adapters (DINOv2 / CLIP / SAM)
Each model entry in configs/deployment/serving.yaml declares its backend, the tasks it
supports and a version; the router resolves (model, task) -> backend.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from foundation_models.base import IMAGENET_MEAN, IMAGENET_STD
from monitoring.metrics.prom import MODEL_LOAD
from serving.routing.batcher import DynamicBatcher

MEAN = np.array(IMAGENET_MEAN, np.float32).reshape(3, 1, 1)
STD = np.array(IMAGENET_STD, np.float32).reshape(3, 1, 1)


def preprocess_rgb(img: np.ndarray, size: int) -> np.ndarray:
    import cv2

    x = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).transpose(2, 0, 1).astype(np.float32) / 255.0
    return (x - MEAN) / STD


@dataclass
class ModelEntry:
    name: str
    backend: str
    tasks: list[str]
    version: str = "1"
    image_size: int = 64
    classes: list[str] = field(default_factory=list)
    impl: Any = None
    batcher: DynamicBatcher | None = None
    load_seconds: float = 0.0
    info: dict[str, Any] = field(default_factory=dict)

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "backend": self.backend, "version": self.version, "tasks": self.tasks,
                "image_size": self.image_size, "classes": self.classes,
                "dynamic_batching": self.batcher is not None and {"max_batch": self.batcher.max_batch,
                                                                  "max_delay_ms": self.batcher.max_delay * 1000},
                "load_seconds": round(self.load_seconds, 3), **self.info}


class OnnxBackend:
    def __init__(self, path: str, threads: int | None = None) -> None:
        from optimization.onnx.export import ort_session

        self.sess = ort_session(path, threads)
        self.input = self.sess.get_inputs()[0].name
        self.outputs = [o.name for o in self.sess.get_outputs()]

    def __call__(self, batch: np.ndarray) -> dict[str, np.ndarray]:
        return dict(zip(self.outputs, self.sess.run(self.outputs, {self.input: batch.astype(np.float32)})))


class TritonBackend:
    """Calls a model hosted by Triton; batching then happens inside Triton."""

    def __init__(self, url: str, model_name: str, version: str = "") -> None:
        import tritonclient.http as httpclient

        self.client = httpclient.InferenceServerClient(url=url)
        self.model_name, self.version = model_name, version
        meta = self.client.get_model_metadata(model_name, version)
        self.input = meta["inputs"][0]["name"]
        self.outputs = [o["name"] for o in meta["outputs"]]
        self._http = httpclient

    def __call__(self, batch: np.ndarray) -> dict[str, np.ndarray]:
        inp = self._http.InferInput(self.input, list(batch.shape), "FP32")
        inp.set_data_from_numpy(batch.astype(np.float32))
        res = self.client.infer(self.model_name, [inp], model_version=self.version,
                                outputs=[self._http.InferRequestedOutput(o) for o in self.outputs])
        return {o: res.as_numpy(o) for o in self.outputs}


class ModelRouter:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.models: dict[str, ModelEntry] = {}

    def load(self) -> None:
        for name, spec in self.config.get("models", {}).items():
            if not spec.get("enabled", True):
                continue
            t0 = time.perf_counter()
            classes = json.loads(Path(spec["classes_file"]).read_text()) if spec.get("classes_file") else []
            entry = ModelEntry(name=name, backend=spec["backend"], tasks=spec["tasks"],
                               version=str(spec.get("version", "1")), image_size=spec.get("image_size", 64),
                               classes=classes)
            if spec["backend"] == "onnxruntime":
                entry.impl = OnnxBackend(spec["path"], spec.get("threads"))
                entry.info["artifact"] = spec["path"]
            elif spec["backend"] == "triton":
                entry.impl = TritonBackend(spec["url"], spec.get("triton_model", name), str(spec.get("version", "")))
            elif spec["backend"] == "pytorch":
                from foundation_models.registry import build_model

                entry.impl = build_model(spec["family"], spec["checkpoint"])
                entry.info["pretrained_weights"] = entry.impl.pretrained
                entry.image_size = entry.impl.contract.image_size
            else:
                raise ValueError(f"unknown backend {spec['backend']}")
            db = spec.get("dynamic_batching")
            if db and spec["backend"] != "pytorch":
                entry.batcher = DynamicBatcher(name, entry.impl, db.get("max_batch", 32), db.get("max_delay_ms", 5))
            entry.load_seconds = time.perf_counter() - t0
            MODEL_LOAD.labels(name).set(entry.load_seconds)
            self.models[name] = entry

    async def start(self) -> None:
        for m in self.models.values():
            if m.batcher:
                await m.batcher.start()

    def resolve(self, model: str | None, task: str) -> ModelEntry:
        if model is None:
            for m in self.models.values():
                if task in m.tasks:
                    return m
            raise KeyError(f"no loaded model supports task '{task}'")
        if model not in self.models:
            raise KeyError(f"model '{model}' is not loaded")
        m = self.models[model]
        if task not in m.tasks:
            raise ValueError(f"model '{model}' does not support task '{task}' (supports {m.tasks})")
        return m

    async def run_tensor(self, m: ModelEntry, x: np.ndarray) -> dict[str, np.ndarray]:
        """Run one preprocessed sample through an array backend (batched if configured)."""
        if m.batcher:
            return await m.batcher.submit(x)
        import asyncio

        out = await asyncio.get_running_loop().run_in_executor(None, m.impl, x[None])
        return {k: v[0] for k, v in out.items()}
