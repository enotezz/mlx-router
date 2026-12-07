import threading
import time
from collections import deque
from concurrent.futures import Future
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


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + 3) // 4)


@dataclass
class Job:
    texts: tuple[str, ...]
    accepted_at: float
    future: Future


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
        self._waiting: deque[tuple[Job, int]] = deque()
        self._waiting_tokens = 0
        self._closed = False

    def try_submit(self, texts: list[str], now: float) -> Job:
        if not texts or any(text == "" for text in texts):
            raise EmptyInput()
        token_counts = [estimate_tokens(text) for text in texts]
        if any(count > self.max_input_tokens for count in token_counts):
            raise InputTooLong()
        job_tokens = sum(token_counts)
        if job_tokens > self.batch_max_tokens:
            raise InputTooLong()
        job = Job(texts=tuple(texts), accepted_at=now, future=Future())
        with self._lock:
            if self._closed:
                raise ShuttingDown()
            if (
                len(self._waiting) >= self.max_requests
                or self._waiting_tokens + job_tokens > self.max_tokens
            ):
                raise Busy()
            self._waiting.append((job, job_tokens))
            self._waiting_tokens += job_tokens
        return job

    def submit_waiting(self, texts: list[str], deadline: float) -> Job:
        if not texts or any(text == "" for text in texts):
            raise EmptyInput()
        token_counts = [estimate_tokens(text) for text in texts]
        if any(count > self.max_input_tokens for count in token_counts):
            raise InputTooLong()
        job_tokens = sum(token_counts)
        if job_tokens > self.batch_max_tokens:
            raise InputTooLong()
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
                    job = Job(
                        texts=tuple(texts),
                        accepted_at=time.monotonic(),
                        future=Future(),
                    )
                    self._waiting.append((job, job_tokens))
                    self._waiting_tokens += job_tokens
                    return job
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RequestExpired()
                self._space.wait(timeout=remaining)

    def pop_batch(self, now: float) -> list[Job]:
        expired: list[Job] = []
        batch: list[Job] = []
        with self._lock:
            while self._waiting and now - self._waiting[0][0].accepted_at >= self.ttl_seconds:
                job, tokens = self._waiting.popleft()
                self._waiting_tokens -= tokens
                expired.append(job)
            batch_tokens = 0
            while self._waiting:
                job, tokens = self._waiting[0]
                if (
                    len(batch) + 1 > self.batch_max_items
                    or batch_tokens + tokens > self.batch_max_tokens
                ):
                    break
                self._waiting.popleft()
                self._waiting_tokens -= tokens
                batch.append(job)
                batch_tokens += tokens
            if expired or batch:
                self._space.notify_all()
        for job in expired:
            job.future.set_exception(RequestExpired())
        return batch

    def close(self) -> None:
        waiting: list[Job] = []
        with self._lock:
            self._closed = True
            self._space.notify_all()
            while self._waiting:
                job, _tokens = self._waiting.popleft()
                waiting.append(job)
            self._waiting_tokens = 0
        for job in waiting:
            job.future.set_exception(ShuttingDown())
