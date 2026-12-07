from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, InvalidStateError
from dataclasses import dataclass

from mlx_router.buckets import bucket_length
from mlx_router.errors import (
    Busy,
    EmptyInput,
    InputTooLong,
    RequestExpired,
    ShuttingDown,
)
from mlx_router.limits import (
    BATCH_MAX_ITEMS,
    FORWARD_MAX_POSITIONS,
    MAX_INPUT_TOKENS,
    MAX_QUEUE_TOKENS,
    MAX_REQUESTS,
)
from mlx_router.prepare import PreparedInput


@dataclass
class Job:
    ids: tuple[int, ...]
    deadline: float
    future: Future[list[float]]
    abort: threading.Event | None = None


class BatchQueue:
    def __init__(
        self,
        ttl_seconds: float,
        max_requests: int = MAX_REQUESTS,
        max_tokens: int = MAX_QUEUE_TOKENS,
        max_input_tokens: int = MAX_INPUT_TOKENS,
        batch_max_items: int = BATCH_MAX_ITEMS,
        forward_max_positions: int = FORWARD_MAX_POSITIONS,
        bucket: Callable[[int], int] | None = None,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_requests = max_requests
        self.max_tokens = max_tokens
        self.max_input_tokens = max_input_tokens
        self.batch_max_items = batch_max_items
        self.forward_max_positions = forward_max_positions
        self.bucket = (
            bucket if bucket is not None else lambda length: bucket_length(length, max_input_tokens)
        )
        self._lock = threading.Lock()
        self._space = threading.Condition(self._lock)
        self._work = threading.Event()
        self._waiting: deque[tuple[Job, int]] = deque()
        self._waiting_tokens = 0
        self._closed = False

    def _checked(self, item: PreparedInput) -> int:
        if not item.ids:
            raise EmptyInput()
        tokens = len(item.ids)
        if tokens > self.max_input_tokens:
            raise InputTooLong()
        return tokens

    def _fits(self, tokens: int) -> bool:
        return (
            len(self._waiting) < self.max_requests
            and self._waiting_tokens + tokens <= self.max_tokens
        )

    def _enqueue(
        self,
        ids: tuple[int, ...],
        tokens: int,
        deadline: float,
        abort: threading.Event | None,
    ) -> Job:
        job = Job(ids=ids, deadline=deadline, future=Future(), abort=abort)
        self._waiting.append((job, tokens))
        self._waiting_tokens += tokens
        return job

    def _abandon(self, jobs: list[Job], exc: BaseException) -> None:
        wanted = {id(job) for job in jobs}
        removed: list[Job] = []
        kept: deque[tuple[Job, int]] = deque()
        while self._waiting:
            job, tokens = self._waiting.popleft()
            if id(job) in wanted:
                self._waiting_tokens -= tokens
                removed.append(job)
            else:
                kept.append((job, tokens))
        self._waiting = kept
        self._space.notify_all()
        for job in removed:
            self._complete(job, exc)

    def try_submit(
        self,
        item: PreparedInput,
        now: float,
        abort: threading.Event | None = None,
    ) -> Job:
        job_tokens = self._checked(item)
        with self._lock:
            if self._closed:
                raise ShuttingDown()
            if not self._fits(job_tokens):
                raise Busy()
            job = self._enqueue(item.ids, job_tokens, now + self.ttl_seconds, abort)
            self._work.set()
        return job

    def submit(
        self,
        items: list[PreparedInput],
        now: float,
        abort: threading.Event | None = None,
    ) -> list[Job]:
        specs = [(item.ids, self._checked(item)) for item in items]
        if not specs:
            return []
        deadline = now + self.ttl_seconds
        admitted: list[Job] = []
        with self._space:
            try:
                if self._closed:
                    raise ShuttingDown()
                if not self._fits(specs[0][1]):
                    raise Busy()
                if abort is not None and abort.is_set():
                    raise RequestExpired()
                while specs:
                    if not self._fits(specs[0][1]):
                        self._work.set()
                        while not self._fits(specs[0][1]):
                            if self._closed:
                                raise ShuttingDown()
                            if abort is not None and abort.is_set():
                                raise RequestExpired()
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                raise RequestExpired()
                            self._space.wait(timeout=remaining)
                        if self._closed:
                            raise ShuttingDown()
                        if (abort is not None and abort.is_set()) or time.monotonic() >= deadline:
                            raise RequestExpired()
                    ids, tokens = specs.pop(0)
                    admitted.append(self._enqueue(ids, tokens, deadline, abort))
                self._work.set()
            except (RequestExpired, ShuttingDown) as exc:
                self._abandon(admitted, exc)
                raise
        return admitted

    def submit_waiting(
        self,
        item: PreparedInput,
        deadline: float,
        abort: threading.Event | None = None,
    ) -> Job:
        job_tokens = self._checked(item)
        with self._space:
            while True:
                if self._closed:
                    raise ShuttingDown()
                now = time.monotonic()
                if now >= deadline:
                    raise RequestExpired()
                if self._fits(job_tokens):
                    if abort is not None and abort.is_set():
                        raise RequestExpired()
                    job = self._enqueue(item.ids, job_tokens, deadline, abort)
                    self._work.set()
                    return job
                if abort is not None and abort.is_set():
                    raise RequestExpired()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RequestExpired()
                self._space.wait(timeout=remaining)

    def note_abort(self, abort: threading.Event) -> None:
        removed: list[Job] = []
        with self._lock:
            abort.set()
            kept: deque[tuple[Job, int]] = deque()
            while self._waiting:
                job, tokens = self._waiting.popleft()
                if job.abort is abort:
                    self._waiting_tokens -= tokens
                    removed.append(job)
                else:
                    kept.append((job, tokens))
            self._waiting = kept
            self._space.notify_all()
        for job in removed:
            self._complete(job, RequestExpired())

    def _complete(self, job: Job, exc: BaseException) -> None:
        if job.future.done():
            return
        try:
            job.future.set_exception(exc)
        except InvalidStateError:
            return

    def _expire(self, job: Job) -> None:
        self._complete(job, RequestExpired())

    def pop_batch(self, now: float) -> list[Job]:
        expired: list[Job] = []
        batch: list[Job] = []
        with self._lock:
            kept: deque[tuple[Job, int]] = deque()
            while self._waiting:
                job, tokens = self._waiting.popleft()
                if now >= job.deadline:
                    self._waiting_tokens -= tokens
                    expired.append(job)
                else:
                    kept.append((job, tokens))
            self._waiting = kept
            if self._waiting:
                head, tokens = self._waiting.popleft()
                self._waiting_tokens -= tokens
                width = self.bucket(len(head.ids))
                limit = max(1, min(self.batch_max_items, self.forward_max_positions // width))
                batch.append(head)
                skipped: deque[tuple[Job, int]] = deque()
                while self._waiting:
                    nxt, nxt_tokens = self._waiting.popleft()
                    if len(batch) < limit and self.bucket(len(nxt.ids)) == width:
                        self._waiting_tokens -= nxt_tokens
                        batch.append(nxt)
                    else:
                        skipped.append((nxt, nxt_tokens))
                self._waiting = skipped
            if expired or batch:
                self._space.notify_all()
        for job in expired:
            self._expire(job)
        return batch

    def close(self) -> None:
        waiting: list[Job] = []
        with self._lock:
            self._closed = True
            self._work.set()
            self._space.notify_all()
            while self._waiting:
                job, _tokens = self._waiting.popleft()
                waiting.append(job)
            self._waiting_tokens = 0
        for job in waiting:
            self._complete(job, ShuttingDown())

    def wait_for_work(self, stop: threading.Event, timeout: float) -> None:
        if stop.is_set():
            self._work.clear()
            return
        deadline = time.monotonic() + timeout
        while not stop.is_set():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            if self._work.wait(min(remaining, 0.05)):
                break
        self._work.clear()
