from __future__ import annotations

import threading
import time
from concurrent.futures import InvalidStateError

from mlx_router.engine import Embedder
from mlx_router.errors import InputTooLong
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
        if job.future.done():
            continue
        try:
            job.future.set_result(part)
        except InvalidStateError:
            continue


def _fail(job: Job, exc: BaseException) -> None:
    if job.future.done():
        return
    try:
        job.future.set_exception(exc)
    except InvalidStateError:
        return


def run_worker(
    queue: BatchQueue,
    embedder: Embedder,
    stop: threading.Event,
    window_seconds: float = 0.02,
) -> None:
    try:
        while True:
            if stop.is_set():
                return
            try:
                batch = queue.pop_batch(time.monotonic())
            except Exception:
                continue
            if not batch:
                queue.wait_for_work(stop, window_seconds)
                continue
            pending = [job for job in batch if not job.future.done()]
            accepted: list[Job] = []
            for job in pending:
                try:
                    over = any(
                        embedder.count_tokens(text) > embedder.max_length
                        for text in job.texts
                    )
                except Exception as exc:
                    _fail(job, exc)
                    continue
                if over:
                    _fail(job, InputTooLong())
                else:
                    accepted.append(job)
            if accepted:
                try:
                    rows = embedder.embed(_texts(accepted))
                    _assign(accepted, rows)
                except Exception:
                    for job in accepted:
                        if job.future.done():
                            continue
                        try:
                            part = embedder.embed(list(job.texts))
                            _assign([job], part)
                        except Exception as exc:
                            _fail(job, exc)
            if stop.is_set():
                return
    finally:
        queue.close()
