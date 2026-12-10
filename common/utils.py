"""Shared utilities: seeding, configuration, hardware metadata, timing and JSON I/O."""
from __future__ import annotations

import json
import os
import platform
import random
import resource
import statistics
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA) for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover - torch is a core dependency
        pass


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Load a YAML config and apply dotted-key overrides, e.g. {"training.epochs": 3}."""
    with open(path) as fh:
        cfg = yaml.safe_load(fh) or {}
    for dotted, value in (overrides or {}).items():
        node = cfg
        keys = dotted.split(".")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    validate_config(cfg)
    return cfg


REQUIRED_SECTIONS = {"experiment": ["name", "seed"], "model": ["name"], "training": ["epochs", "batch_size", "learning_rate"]}


def validate_config(cfg: dict[str, Any]) -> None:
    """Fail fast on missing keys or obviously invalid values for training configs."""
    if "experiment" not in cfg:  # non-training configs (data, deployment) are free-form
        return
    for section, keys in REQUIRED_SECTIONS.items():
        if section not in cfg:
            raise ValueError(f"config missing section '{section}'")
        for key in keys:
            if key not in cfg[section]:
                raise ValueError(f"config missing '{section}.{key}'")
    tr = cfg["training"]
    if tr["epochs"] <= 0 or tr["batch_size"] <= 0 or tr["learning_rate"] <= 0:
        raise ValueError("epochs, batch_size and learning_rate must be positive")
    if tr.get("precision", "fp32") not in {"fp32", "fp16", "bf16"}:
        raise ValueError("training.precision must be fp32, fp16 or bf16")


def hardware_info() -> dict[str, Any]:
    """Record hardware and software versions; every benchmark report embeds this."""
    info: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu": _cpu_model(),
        "cpu_count": os.cpu_count(),
        "ram_gb": round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1),
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
        info["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            info["gpu"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1)
    except ImportError:
        pass
    for mod in ("onnx", "onnxruntime", "transformers", "peft", "ray"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:
            pass
    return info


def _cpu_model() -> str:
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            if line.startswith("Model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def peak_rss_mb() -> float:
    """Peak resident set size of this process in MB (Linux reports KB)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def save_json(obj: Any, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=_json_default)
    return path


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


@dataclass
class LatencyStats:
    samples_ms: list[float] = field(default_factory=list)

    def add(self, ms: float) -> None:
        self.samples_ms.append(ms)

    def summary(self) -> dict[str, float]:
        s = sorted(self.samples_ms)
        if not s:
            return {}
        pct = lambda p: s[min(len(s) - 1, int(round(p / 100 * (len(s) - 1))))]  # noqa: E731
        return {
            "n": len(s),
            "mean_ms": round(statistics.fmean(s), 3),
            "p50_ms": round(pct(50), 3),
            "p95_ms": round(pct(95), 3),
            "p99_ms": round(pct(99), 3),
            "min_ms": round(s[0], 3),
            "max_ms": round(s[-1], 3),
        }


@contextmanager
def timed() -> Iterator[dict[str, float]]:
    out: dict[str, float] = {}
    t0 = time.perf_counter()
    try:
        yield out
    finally:
        out["seconds"] = time.perf_counter() - t0
