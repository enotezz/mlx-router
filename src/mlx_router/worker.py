from __future__ import annotations

import threading
import time
from concurrent.futures import InvalidStateError

from mlx_router.errors import InputTooLong
from mlx_router.queue import BatchQueue, Job


def _assign(batch: list[Job], rows: list[list[float]]) -> None:
    if len(rows) != len(batch):
        raise RuntimeError(f"expected {len(batch)} embeddings, got {len(rows)}")
    for job, vector in zip(batch, rows, strict=True):
        if job.future.done():
            continue
        try:
            job.future.set_result(vector)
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
    embedder: object,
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
            stored: list[list[int]] = []
            for job in pending:
                ids = list(job.ids)
                try:
                    if len(ids) > embedder.max_length:
                        raise InputTooLong()
                except Exception as exc:
                    _fail(job, exc)
                    continue
                accepted.append(job)
                stored.append(ids)
            if accepted:
                try:
                    rows = embedder.embed(stored)
                except Exception:
                    for job, ids in zip(accepted, stored, strict=True):
                        if job.future.done():
                            continue
                        try:
                            part = embedder.embed([ids])
                            _assign([job], part)
                        except Exception as exc:
                            _fail(job, exc)
                else:
                    try:
                        _assign(accepted, rows)
                    except Exception as exc:
                        for job in accepted:
                            _fail(job, exc)
            if stop.is_set():
                return
    finally:
        queue.close()
