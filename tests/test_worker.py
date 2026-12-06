import threading
import time

from mlx_router.queue import BatchQueue
from mlx_router.worker import run_worker


class _Embedder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(index)] for index, _text in enumerate(texts)]


def test_worker_embeds_one_batch_then_stops():
    queue = BatchQueue(ttl_seconds=30)
    now = time.monotonic()
    first = queue.try_submit(["aa", "bb"], now=now)
    second = queue.try_submit(["cc"], now=now)
    stop = threading.Event()
    stop.set()
    embedder = _Embedder()
    run_worker(queue, embedder, stop, window_seconds=0.02)
    assert embedder.calls == [["aa", "bb", "cc"]]
    assert first.future.result(timeout=1) == [[0.0], [1.0]]
    assert second.future.result(timeout=1) == [[2.0]]
