import threading
import time
from collections import deque
from concurrent.futures import Future, InvalidStateError
from dataclasses import dataclass

from mlx_router.errors import (
    Busy,
    EmptyInput,
    InputTooLong,
    RequestExpired,
    ShuttingDown,
)
from mlx_router.limits import (
    BATCH_MAX_ITEMS,
    BATCH_MAX_TOKENS,
    MAX_INPUT_TOKENS,
    MAX_QUEUE_TOKENS,
    MAX_REQUESTS,
)
from mlx_router.prepare import PreparedInput


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


@dataclass
class Job:
    rows: tuple[tuple[int, ...], ...]
    accepted_at: float
    future: Future
    abort: threading.Event | None = None


class BatchQueue:
    def __init__(
        self,
        ttl_seconds: float,
        max_requests: int = MAX_REQUESTS,
        max_tokens: int = MAX_QUEUE_TOKENS,
        max_input_tokens: int = MAX_INPUT_TOKENS,
        batch_max_tokens: int = BATCH_MAX_TOKENS,
        batch_max_items: int = BATCH_MAX_ITEMS,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_requests = max_requests
        self.max_tokens = max_tokens
        self.max_input_tokens = max_input_tokens
        self.batch_max_tokens = batch_max_tokens
        self.batch_max_items = batch_max_items
        self._lock = threading.Lock()
        self._space = threading.Condition(self._lock)
        self._work = threading.Event()
        self._waiting: deque[tuple[Job, int]] = deque()
        self._waiting_tokens = 0
        self._closed = False

    def _checked(self, items: list[PreparedInput]) -> tuple[tuple[tuple[int, ...], ...], int]:
        if not items or any(not item.ids or item.weight < 1 for item in items):
            raise EmptyInput()
        if any(item.weight > self.max_input_tokens for item in items):
            raise InputTooLong()
        job_tokens = sum(item.weight for item in items)
        if len(items) > self.batch_max_items or job_tokens > self.batch_max_tokens:
            raise InputTooLong()
        return tuple(item.ids for item in items), job_tokens

    def split(self, items: list[PreparedInput]) -> list[list[PreparedInput]]:
        if not items or any(not item.ids or item.weight < 1 for item in items):
            raise EmptyInput()
        if any(item.weight > self.max_input_tokens for item in items):
            raise InputTooLong()
        groups: list[list[PreparedInput]] = []
        current: list[PreparedInput] = []
        current_tokens = 0
        for item in items:
            if current and (
                len(current) >= self.batch_max_items
                or current_tokens + item.weight > self.batch_max_tokens
            ):
                groups.append(current)
                current = []
                current_tokens = 0
            current.append(item)
            current_tokens += item.weight
        groups.append(current)
        return groups

    def try_submit(self, items: list[PreparedInput], now: float) -> Job:
        checked, job_tokens = self._checked(items)
        with self._lock:
            if self._closed:
                raise ShuttingDown()
            if (
                len(self._waiting) >= self.max_requests
                or self._waiting_tokens + job_tokens > self.max_tokens
            ):
                raise Busy()
            job = Job(rows=checked, accepted_at=now, future=Future())
            self._waiting.append((job, job_tokens))
            self._waiting_tokens += job_tokens
            self._work.set()
        return job

    def submit_waiting(
        self,
        items: list[PreparedInput],
        deadline: float,
        abort: threading.Event | None = None,
    ) -> Job:
        checked, job_tokens = self._checked(items)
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
                        accepted_at=time.monotonic(),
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
        removed: Job | None = None
        with self._lock:
            abort.set()
            kept: deque[tuple[Job, int]] = deque()
            while self._waiting:
                job, tokens = self._waiting.popleft()
                if removed is None and job.abort is abort:
                    self._waiting_tokens -= tokens
                    removed = job
                else:
                    kept.append((job, tokens))
            self._waiting = kept
            self._space.notify_all()
        if removed is not None:
            self._complete(removed, RequestExpired())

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
                if now - job.accepted_at >= self.ttl_seconds:
                    self._waiting_tokens -= tokens
                    expired.append(job)
                else:
                    kept.append((job, tokens))
            self._waiting = kept
            batch_tokens = 0
            batch_items = 0
            while self._waiting:
                job, tokens = self._waiting[0]
                row_count = len(job.rows)
                if (
                    batch_items + row_count > self.batch_max_items
                    or batch_tokens + tokens > self.batch_max_tokens
                ):
                    break
                self._waiting.popleft()
                self._waiting_tokens -= tokens
                batch.append(job)
                batch_tokens += tokens
                batch_items += row_count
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
