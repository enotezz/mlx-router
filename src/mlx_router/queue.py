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
    rows: tuple[tuple[int, ...], ...]
    deadline: float
    future: Future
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

    def _checked(self, item: PreparedInput) -> tuple[tuple[tuple[int, ...], ...], int]:
        if not item.ids:
            raise EmptyInput()
        tokens = len(item.ids)
        if tokens > self.max_input_tokens:
            raise InputTooLong()
        return (item.ids,), tokens

    def try_submit(
        self,
        item: PreparedInput,
        now: float,
        abort: threading.Event | None = None,
    ) -> Job:
        checked, job_tokens = self._checked(item)
        with self._lock:
            if self._closed:
                raise ShuttingDown()
            if (
                len(self._waiting) >= self.max_requests
                or self._waiting_tokens + job_tokens > self.max_tokens
            ):
                raise Busy()
            job = Job(
                rows=checked,
                deadline=now + self.ttl_seconds,
                future=Future(),
                abort=abort,
            )
            self._waiting.append((job, job_tokens))
            self._waiting_tokens += job_tokens
            self._work.set()
        return job

    def submit_waiting(
        self,
        item: PreparedInput,
        deadline: float,
        abort: threading.Event | None = None,
    ) -> Job:
        checked, job_tokens = self._checked(item)
        with self._space:
            while True:
                if self._closed:
                    raise ShuttingDown()
                now = time.monotonic()
                if now >= deadline:
                    raise RequestExpired()
                if (
                    len(self._waiting) < self.max_requests
                    and self._waiting_tokens + job_tokens <= self.max_tokens
                ):
                    if abort is not None and abort.is_set():
                        raise RequestExpired()
                    job = Job(
                        rows=checked,
                        deadline=deadline,
                        future=Future(),
                        abort=abort,
                    )
                    self._waiting.append((job, job_tokens))
                    self._waiting_tokens += job_tokens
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
                job, tokens = self._waiting.popleft()
                self._waiting_tokens -= tokens
                batch.append(job)
                width = self.bucket(len(job.rows[0]))
                count = 1
                skipped: deque[tuple[Job, int]] = deque()
                while self._waiting:
                    nxt, nxt_tokens = self._waiting.popleft()
                    nxt_width = self.bucket(len(nxt.rows[0]))
                    if (
                        nxt_width == width
                        and count + 1 <= self.batch_max_items
                        and (count + 1) * width <= self.forward_max_positions
                    ):
                        self._waiting_tokens -= nxt_tokens
                        batch.append(nxt)
                        count += 1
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
