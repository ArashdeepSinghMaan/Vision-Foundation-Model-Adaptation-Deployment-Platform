"""Environmental condition transforms on uint8 RGB images (OpenCV, no float round-trips
beyond small per-image buffers). Used both to synthesise adverse-weather data and as
corruptions for robustness evaluation (README §7.3)."""
from __future__ import annotations

import cv2
import numpy as np

CONDITIONS = ("clear", "night", "fog", "rain", "low_contrast", "motion_blur", "noise")


def apply_condition(img: np.ndarray, condition: str, rng: np.random.Generator,
                    horizon_y: int | None = None) -> np.ndarray:
    if condition == "clear":
        return img.copy()
    fn = _OPS.get(condition)
    if fn is None:
        raise ValueError(f"unknown condition '{condition}', choose from {CONDITIONS}")
    return fn(img, rng, horizon_y if horizon_y is not None else img.shape[0] // 3)


def fog(img, rng, horizon_y):
    h, w = img.shape[:2]
    y = np.arange(h, dtype=np.float32)[:, None]
    # Distance grows towards the horizon; sky is "infinitely" far.
    depth = np.clip((h - y) / max(h - horizon_y, 1), 0, None)
    depth[: horizon_y] = 3.0
    beta = rng.uniform(0.9, 1.8)
    alpha = (1.0 - np.exp(-beta * depth))[..., None]
    fog_val = rng.uniform(185, 225)
    out = img.astype(np.float32) * (1 - alpha) + fog_val * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def rain(img, rng, horizon_y):
    h, w = img.shape[:2]
    layer = np.zeros((h, w), np.uint8)
    n = int(rng.uniform(0.08, 0.16) * h * w / 10)
    slant = rng.uniform(-0.4, 0.1)
    for _ in range(n):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        length = int(rng.integers(4, 10))
        cv2.line(layer, (x, y), (int(x + slant * length), y + length), int(rng.integers(120, 220)), 1,
                 cv2.LINE_AA)
    darker = cv2.convertScaleAbs(img, alpha=rng.uniform(0.6, 0.8), beta=0)
    darker = cv2.GaussianBlur(darker, (3, 3), 0)
    streaks = cv2.cvtColor(layer, cv2.COLOR_GRAY2RGB)
    # Wet road: specular sheen below the horizon.
    sheen = np.zeros_like(img)
    sheen[horizon_y:] = (35, 35, 40)
    return cv2.add(cv2.addWeighted(darker, 1.0, streaks, 0.55, 0), sheen)


def night(img, rng, horizon_y):
    h, w = img.shape[:2]
    gamma = rng.uniform(2.2, 3.2)
    lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255 * rng.uniform(0.6, 0.9), 0, 255).astype(np.uint8)
    dark = cv2.LUT(img, lut)
    dark = cv2.add(dark, np.full_like(dark, (0, 0, 8)))  # slight blue cast
    # Headlight cone at the bottom centre.
    cone = np.zeros((h, w), np.uint8)
    pts = np.array([[w * 0.5, horizon_y + 6], [w * 0.05, h], [w * 0.95, h]], np.int32)
    cv2.fillConvexPoly(cone, pts, 255)
    cone = cv2.GaussianBlur(cone, (0, 0), w / 10).astype(np.float32) / 255.0 * rng.uniform(0.25, 0.45)
    lit = img.astype(np.float32) * cone[..., None] + dark.astype(np.float32) * (1 - cone[..., None])
    noisy = lit + rng.normal(0, 6, lit.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def low_contrast(img, rng, horizon_y):
    k = rng.uniform(0.25, 0.4)
    mean = img.reshape(-1, 3).mean(0)
    return np.clip(mean + (img.astype(np.float32) - mean) * k, 0, 255).astype(np.uint8)


def motion_blur(img, rng, horizon_y):
    k = int(rng.integers(7, 12))
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2] = 1.0 / k
    angle = rng.uniform(-15, 15)
    rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    kernel /= max(kernel.sum(), 1e-6)
    return cv2.filter2D(img, -1, kernel)


def noise(img, rng, horizon_y):
    sigma = rng.uniform(18, 30)
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


_OPS = {"fog": fog, "rain": rain, "night": night, "low_contrast": low_contrast,
        "motion_blur": motion_blur, "noise": noise}
