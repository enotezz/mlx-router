from __future__ import annotations

import threading
import time
from concurrent.futures import InvalidStateError

from mlx_router.errors import InputTooLong
from mlx_router.queue import BatchQueue, Job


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
            stored: list[list[list[int]]] = []
            batched_ids: list[list[int]] | None = None
            if pending:
                texts = [text for job in pending for text in job.texts]
                try:
                    batched_ids = embedder.tokenize(texts)
                    if len(batched_ids) != len(texts):
                        raise RuntimeError(
                            f"expected {len(texts)} token rows, got {len(batched_ids)}"
                        )
                except Exception:
                    batched_ids = None
            if batched_ids is None:
                for job in pending:
                    try:
                        ids = embedder.tokenize(list(job.texts))
                        if len(ids) != len(job.texts):
                            raise RuntimeError(
                                f"expected {len(job.texts)} token rows, got {len(ids)}"
                            )
                        if any(len(row) > embedder.max_length for row in ids):
                            raise InputTooLong()
                    except Exception as exc:
                        _fail(job, exc)
                        continue
                    accepted.append(job)
                    stored.append(ids)
            else:
                offset = 0
                for job in pending:
                    count = len(job.texts)
                    ids = batched_ids[offset : offset + count]
                    offset += count
                    try:
                        if any(len(row) > embedder.max_length for row in ids):
                            raise InputTooLong()
                    except Exception as exc:
                        _fail(job, exc)
                        continue
                    accepted.append(job)
                    stored.append(ids)
            if accepted:
                flat = [row for ids in stored for row in ids]
                try:
                    rows = embedder.embed(flat)
                except Exception:
                    for job, ids in zip(accepted, stored, strict=True):
                        if job.future.done():
                            continue
                        try:
                            part = embedder.embed(ids)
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
