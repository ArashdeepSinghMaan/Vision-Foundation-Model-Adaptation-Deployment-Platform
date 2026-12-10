"""Server-side dynamic batching for local backends (the same idea as Triton's
``dynamic_batching``): requests are queued and executed together when ``max_batch`` is
reached or the oldest request has waited ``max_delay_ms``."""
from __future__ import annotations

import asyncio
import time
from typing import Callable

import numpy as np

from monitoring.metrics.prom import BATCH_SIZE, QUEUE_LEN, STAGE_LATENCY


class DynamicBatcher:
    def __init__(self, name: str, run_batch: Callable[[np.ndarray], dict[str, np.ndarray]], max_batch: int = 32,
                 max_delay_ms: float = 5.0) -> None:
        self.name = name
        self.run_batch = run_batch
        self.max_batch = max_batch
        self.max_delay = max_delay_ms / 1000
        self.queue: asyncio.Queue | None = None
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        self.queue = asyncio.Queue()
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()

    async def submit(self, x: np.ndarray) -> dict[str, np.ndarray]:
        """``x``: one preprocessed sample [C, H, W]. Returns that sample's outputs."""
        assert self.queue is not None, "batcher not started"
        fut = asyncio.get_running_loop().create_future()
        await self.queue.put((x, fut))
        QUEUE_LEN.labels(self.name).set(self.queue.qsize())
        return await fut

    async def _loop(self) -> None:
        assert self.queue is not None
        loop = asyncio.get_running_loop()
        while True:
            x, fut = await self.queue.get()
            items = [(x, fut)]
            deadline = time.perf_counter() + self.max_delay
            while len(items) < self.max_batch:
                timeout = deadline - time.perf_counter()
                if timeout <= 0:
                    break
                try:
                    items.append(await asyncio.wait_for(self.queue.get(), timeout))
                except asyncio.TimeoutError:
                    break
            QUEUE_LEN.labels(self.name).set(self.queue.qsize())
            batch = np.stack([i[0] for i in items])
            BATCH_SIZE.labels(self.name).observe(len(items))
            t0 = time.perf_counter()
            try:
                out = await loop.run_in_executor(None, self.run_batch, batch)
            except Exception as e:  # propagate to every waiting request
                for _, f in items:
                    if not f.done():
                        f.set_exception(e)
                continue
            STAGE_LATENCY.labels(self.name, "model").observe(time.perf_counter() - t0)
            for j, (_, f) in enumerate(items):
                if not f.done():
                    f.set_result({k: v[j] for k, v in out.items()})
