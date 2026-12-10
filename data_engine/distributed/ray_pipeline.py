"""Distributed decode + preprocessing with Ray Data (README §5.6).

Reads the WebDataset shards, decodes JPEGs and applies resize/normalise in parallel
``map_batches`` tasks, then streams NCHW float batches to the consumer. On a single
machine Ray uses local worker processes; on a cluster the same code scales across
nodes by pointing ``ray.init`` at the cluster address.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from foundation_models.base import IMAGENET_MEAN, IMAGENET_STD

_MEAN = np.array(IMAGENET_MEAN, np.float32).reshape(1, 3, 1, 1)
_STD = np.array(IMAGENET_STD, np.float32).reshape(1, 3, 1, 1)


def _decode_preprocess(batch: dict[str, Any], size: int) -> dict[str, np.ndarray]:
    imgs = []
    for raw in batch["jpg"]:
        im = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)[..., ::-1]
        imgs.append(im)
    x = np.stack(imgs).transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    x = (x - _MEAN) / _STD
    labels = np.array([int(m["label_id"]) for m in _ensure_json(batch["json"])], np.int64)
    return {"image": x, "label": labels}


def build_dataset(shard_paths: list[str | Path], image_size: int = 64, batch_size: int = 64,
                  concurrency: int | None = None):
    import ray

    ds = ray.data.read_webdataset([str(p) for p in shard_paths], decoder=None)
    return ds.map_batches(_decode_preprocess, fn_kwargs={"size": image_size}, batch_size=batch_size,
                          batch_format="numpy", concurrency=concurrency)


def _ensure_json(batch_json) -> list[dict[str, Any]]:
    import json

    return [m if isinstance(m, dict) else json.loads(bytes(m)) for m in batch_json]


def iter_torch_batches(shard_paths: list[str | Path], image_size: int = 64, batch_size: int = 64,
                       concurrency: int | None = None) -> Iterator[tuple[Any, Any]]:
    import torch

    ds = build_dataset(shard_paths, image_size, batch_size, concurrency)
    for b in ds.iter_batches(batch_size=batch_size, batch_format="numpy"):
        yield torch.from_numpy(b["image"]), torch.from_numpy(b["label"])
