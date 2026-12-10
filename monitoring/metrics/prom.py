"""Prometheus metrics for the gateway (README §10.2-10.3)."""
from __future__ import annotations

import os
import threading
import time

import psutil
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

REGISTRY = CollectorRegistry()
LAT_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5)

REQUESTS = Counter("vfp_requests_total", "Inference requests", ["model", "endpoint", "status"], registry=REGISTRY)
LATENCY = Histogram("vfp_request_latency_seconds", "End-to-end request latency", ["model", "endpoint"],
                    buckets=LAT_BUCKETS, registry=REGISTRY)
STAGE_LATENCY = Histogram("vfp_stage_latency_seconds", "Per-stage latency", ["model", "stage"],
                          buckets=LAT_BUCKETS, registry=REGISTRY)
BATCH_SIZE = Histogram("vfp_batch_size", "Executed batch size", ["model"],
                       buckets=(1, 2, 4, 8, 16, 32, 64), registry=REGISTRY)
QUEUE_LEN = Gauge("vfp_queue_length", "Requests waiting for a batch slot", ["model"], registry=REGISTRY)
MODEL_LOAD = Gauge("vfp_model_load_seconds", "Model load time", ["model"], registry=REGISTRY)
CPU = Gauge("vfp_process_cpu_percent", "Gateway process CPU percent", registry=REGISTRY)
RSS = Gauge("vfp_process_rss_bytes", "Gateway resident memory", registry=REGISTRY)
SYS_CPU = Gauge("vfp_system_cpu_percent", "System CPU percent", registry=REGISTRY)
SYS_MEM = Gauge("vfp_system_memory_percent", "System memory percent", registry=REGISTRY)
GPU_UTIL = Gauge("vfp_gpu_utilisation_percent", "GPU utilisation (NVML)", ["gpu"], registry=REGISTRY)
GPU_MEM = Gauge("vfp_gpu_memory_used_bytes", "GPU memory used (NVML)", ["gpu"], registry=REGISTRY)


class SystemSampler(threading.Thread):
    """Background sampler for host (psutil) and GPU (NVML, if present) metrics.
    In a full deployment GPU metrics come from NVIDIA DCGM Exporter instead."""

    def __init__(self, interval: float = 2.0) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.proc = psutil.Process(os.getpid())
        self._nvml = None
        try:
            import pynvml

            pynvml.nvmlInit()
            self._nvml = pynvml
        except Exception:
            pass

    def sample(self) -> None:
        CPU.set(self.proc.cpu_percent(None))
        RSS.set(self.proc.memory_info().rss)
        SYS_CPU.set(psutil.cpu_percent(None))
        SYS_MEM.set(psutil.virtual_memory().percent)
        if self._nvml:
            n = self._nvml
            for i in range(n.nvmlDeviceGetCount()):
                h = n.nvmlDeviceGetHandleByIndex(i)
                GPU_UTIL.labels(str(i)).set(n.nvmlDeviceGetUtilizationRates(h).gpu)
                GPU_MEM.labels(str(i)).set(n.nvmlDeviceGetMemoryInfo(h).used)

    def run(self) -> None:
        while True:
            self.sample()
            time.sleep(self.interval)
