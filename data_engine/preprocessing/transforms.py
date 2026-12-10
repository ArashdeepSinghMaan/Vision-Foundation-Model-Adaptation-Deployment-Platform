"""Configurable preprocessing (README §5.4).

Pipelines are built from config lists, e.g.::

    preprocessing:
      train:
        - {op: resize, size: 64}
        - {op: hflip, p: 0.5}
        - {op: color_jitter, brightness: 0.2, contrast: 0.2}
        - {op: to_tensor}
        - {op: normalize, mean: imagenet}
      eval:
        - {op: resize, size: 64}
        - {op: to_tensor}
        - {op: normalize, mean: imagenet}

Operations act on RGB uint8 HWC NumPy arrays until ``to_tensor``.
"""
from __future__ import annotations

from typing import Any, Callable

import cv2
import numpy as np
import torch

from foundation_models.base import IMAGENET_MEAN, IMAGENET_STD

NORMS = {"imagenet": (IMAGENET_MEAN, IMAGENET_STD),
         "clip": ((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))}


class Compose:
    def __init__(self, ops: list[Callable[[Any], Any]], spec: list[dict[str, Any]] | None = None) -> None:
        self.ops = ops
        self.spec = spec or []

    def __call__(self, x: Any) -> Any:
        for op in self.ops:
            x = op(x)
        return x

    def __repr__(self) -> str:
        return f"Compose({self.spec})"


def _resize(size: int, interpolation: str = "area"):
    interp = {"area": cv2.INTER_AREA, "linear": cv2.INTER_LINEAR, "nearest": cv2.INTER_NEAREST}[interpolation]
    return lambda im: cv2.resize(im, (size, size), interpolation=interp)


def _random_resized_crop(size: int, scale=(0.7, 1.0)):
    def f(im):
        h, w = im.shape[:2]
        s = np.sqrt(np.random.uniform(*scale))
        ch, cw = max(int(h * s), 8), max(int(w * s), 8)
        y, x = np.random.randint(0, h - ch + 1), np.random.randint(0, w - cw + 1)
        return cv2.resize(im[y:y + ch, x:x + cw], (size, size), interpolation=cv2.INTER_AREA)
    return f


def _hflip(p: float = 0.5):
    return lambda im: np.ascontiguousarray(im[:, ::-1]) if np.random.rand() < p else im


def _color_jitter(brightness: float = 0.0, contrast: float = 0.0):
    def f(im):
        a = 1 + np.random.uniform(-contrast, contrast)
        b = 255 * np.random.uniform(-brightness, brightness)
        mean = im.mean()
        return cv2.convertScaleAbs(im, alpha=a, beta=b + (1 - a) * mean)
    return f


def _bgr2rgb():
    return lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2RGB)


def _to_tensor():
    return lambda im: torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float().div_(255.0)


def _normalize(mean: str | list[float] = "imagenet", std: list[float] | None = None):
    if isinstance(mean, str):
        mean, std = NORMS[mean]
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return lambda t: (t - m) / s


OPS: dict[str, Callable[..., Callable]] = {
    "resize": _resize, "random_resized_crop": _random_resized_crop, "hflip": _hflip,
    "color_jitter": _color_jitter, "bgr2rgb": _bgr2rgb, "to_tensor": _to_tensor, "normalize": _normalize,
}


def build_transforms(spec: list[dict[str, Any]]) -> Compose:
    ops = []
    for step in spec:
        step = dict(step)
        name = step.pop("op")
        if name not in OPS:
            raise ValueError(f"unknown preprocessing op '{name}', choose from {sorted(OPS)}")
        ops.append(OPS[name](**step))
    return Compose(ops, spec)


def default_spec(size: int = 64, train: bool = False) -> list[dict[str, Any]]:
    spec: list[dict[str, Any]] = [{"op": "resize", "size": size}]
    if train:
        spec = [{"op": "random_resized_crop", "size": size}, {"op": "hflip", "p": 0.5},
                {"op": "color_jitter", "brightness": 0.1, "contrast": 0.1}]
    return spec + [{"op": "to_tensor"}, {"op": "normalize", "mean": "imagenet"}]
