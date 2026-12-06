from __future__ import annotations

import threading
import time

from mlx_router.engine import Embedder
from mlx_router.queue import BatchQueue, Job


def _texts(batch: list[Job]) -> list[str]:
    texts: list[str] = []
    for job in batch:
        texts.extend(job.texts)
    return texts


def _assign(batch: list[Job], rows: list[list[float]]) -> None:
    offset = 0
    parts: list[list[list[float]]] = []
    for job in batch:
        count = len(job.texts)
        parts.append(rows[offset : offset + count])
        offset += count
    if offset != len(rows):
        raise RuntimeError(f"expected {offset} embeddings, got {len(rows)}")
    for job, part in zip(batch, parts, strict=True):
        job.future.set_result(part)


def run_worker(
    queue: BatchQueue,
    embedder: Embedder,
    stop: threading.Event,
    window_seconds: float = 0.02,
) -> None:
    while True:
        batch = queue.pop_batch(time.monotonic())
        if not batch:
            if stop.is_set():
                return
            stop.wait(window_seconds)
            continue
        try:
            rows = embedder.embed(_texts(batch))
            _assign(batch, rows)
        except Exception as exc:
            for job in batch:
                if not job.future.done():
                    job.future.set_exception(exc)
