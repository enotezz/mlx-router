from __future__ import annotations

import itertools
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


_batches = itertools.count(1)


def _stamp(jobs: list[Job], started: float) -> None:
    batch = next(_batches)
    seconds = time.time() - started
    for job in jobs:
        job.embed_started = started
        job.embed_batch = batch
        job.embed_seconds = seconds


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
                started = time.time()
                try:
                    rows = embedder.embed(stored)
                except Exception:
                    for job, ids in zip(accepted, stored, strict=True):
                        if job.future.done():
                            continue
                        part_started = time.time()
                        try:
                            part = embedder.embed([ids])
                        except Exception as exc:
                            _stamp([job], part_started)
                            _fail(job, exc)
                        else:
                            _stamp([job], part_started)
                            try:
                                _assign([job], part)
                            except Exception as exc:
                                _fail(job, exc)
                else:
                    _stamp(accepted, started)
                    try:
                        _assign(accepted, rows)
                    except Exception as exc:
                        for job in accepted:
                            _fail(job, exc)
            if stop.is_set():
                return
    finally:
        queue.close()
