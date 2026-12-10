"""Lightweight performance guards (CPU). Thresholds are deliberately loose; the real
benchmarks live in benchmarks/ and record hardware with their results."""
import time

import pytest
import torch

from training.model import build_classifier

pytestmark = pytest.mark.performance


def test_tiny_vit_cpu_latency_budget():
    torch.set_num_threads(1)
    m = build_classifier("random:tiny", 5).eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.inference_mode():
        for _ in range(5):
            m(x)
        t = time.perf_counter()
        for _ in range(20):
            m(x)
    assert (time.perf_counter() - t) / 20 < 0.25
