import threading
import time

from mlx_router import worker as worker_mod
from mlx_router.errors import InputTooLong, ShuttingDown
from mlx_router.prepare import PreparedInput
from mlx_router.queue import BatchQueue
from mlx_router.worker import run_worker


def _row(ids: tuple[int, ...] = (1,)) -> PreparedInput:
    return PreparedInput(ids=ids)


class _Embedder:
    def __init__(self) -> None:
        self.calls: list[list[list[int]]] = []

    def tokenize(self, texts: list[str]) -> list[list[int]]:
        return [[1] for _text in texts]

    def embed(self, ids: list[list[int]]) -> list[list[float]]:
        self.calls.append([list(row) for row in ids])
        return [[float(index)] for index, _row in enumerate(ids)]

    max_length = 2048


def test_worker_embeds_one_batch_then_stops():
    queue = BatchQueue(ttl_seconds=30)
    now = time.monotonic()
    first = queue.try_submit(_row(), now=now)
    middle = queue.try_submit(_row(), now=now)
    second = queue.try_submit(_row(), now=now)
    stop = threading.Event()
    embedder = _Embedder()
    thread = threading.Thread(target=run_worker, args=(queue, embedder, stop))
    thread.start()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and not embedder.calls:
        time.sleep(0.005)
    assert embedder.calls == [[[1], [1], [1]]]
    stop.set()
    thread.join(timeout=2)
    assert first.future.result(timeout=1) == [0.0]
    assert middle.future.result(timeout=1) == [1.0]
    assert second.future.result(timeout=1) == [2.0]
    assert not thread.is_alive()


def test_stop_fails_the_next_batch():
    queue = BatchQueue(ttl_seconds=30, batch_max_items=1)
    now = time.monotonic()
    first = queue.try_submit(_row(), now=now)
    second = queue.try_submit(_row(), now=now)
    started = threading.Event()
    release = threading.Event()

    class _Block:
        def tokenize(self, texts: list[str]) -> list[list[int]]:
            return [[1] for _text in texts]

        def embed(self, ids: list[list[int]]) -> list[list[float]]:
            started.set()
            assert release.wait(timeout=2)
            return [[1.0] for _row in ids]

        max_length = 2048

    stop = threading.Event()
    thread = threading.Thread(target=run_worker, args=(queue, _Block(), stop))
    thread.start()
    assert started.wait(timeout=2)
    stop.set()
    release.set()
    thread.join(timeout=2)
    assert first.future.result(timeout=1) == [1.0]
    assert isinstance(second.future.exception(timeout=1), ShuttingDown)
    assert not thread.is_alive()


def test_cancelled_job_does_not_fail_its_sibling():
    queue = BatchQueue(ttl_seconds=30)
    now = time.monotonic()
    cancelled = queue.try_submit(_row(), now=now)
    sibling = queue.try_submit(_row(), now=now)
    cancelled.future.cancel()
    stop = threading.Event()
    embedder = _Embedder()
    thread = threading.Thread(target=run_worker, args=(queue, embedder, stop))
    thread.start()
    assert sibling.future.result(timeout=2) == [0.0]
    stop.set()
    thread.join(timeout=2)
    assert embedder.calls == [[[1]]]


def test_one_bad_job_does_not_fail_its_sibling():
    queue = BatchQueue(ttl_seconds=30)
    now = time.monotonic()
    good = queue.try_submit(_row(), now=now)
    bad = queue.try_submit(_row((2,)), now=now)

    class _Flaky:
        def tokenize(self, texts: list[str]) -> list[list[int]]:
            return [[2] if text == "bad" else [1] for text in texts]

        def embed(self, batch: list[list[int]]) -> list[list[float]]:
            if len(batch) > 1 or any(row == [2] for row in batch):
                raise RuntimeError("bad row")
            return [[1.0] for _row in batch]

        max_length = 2048

    stop = threading.Event()
    thread = threading.Thread(target=run_worker, args=(queue, _Flaky(), stop))
    thread.start()
    assert good.future.result(timeout=2) == [1.0]
    assert str(bad.future.exception(timeout=1)) == "bad row"
    stop.set()
    thread.join(timeout=2)


def test_overlong_tokenizer_text_skips_the_forward():
    queue = BatchQueue(ttl_seconds=30)
    now = time.monotonic()
    short = queue.try_submit(_row(), now=now)
    long = queue.try_submit(_row((0,) * 3000), now=now)

    class _Count:
        def __init__(self) -> None:
            self.calls: list[list[list[int]]] = []

        def tokenize(self, texts: list[str]) -> list[list[int]]:
            return [[0] * 3000 if text == "long" else [1] for text in texts]

        def embed(self, ids: list[list[int]]) -> list[list[float]]:
            self.calls.append([list(row) for row in ids])
            return [[0.5] for _row in ids]

        max_length = 2048

    embedder = _Count()
    stop = threading.Event()
    thread = threading.Thread(target=run_worker, args=(queue, embedder, stop))
    thread.start()
    assert short.future.result(timeout=2) == [0.5]
    assert isinstance(long.future.exception(timeout=1), InputTooLong)
    stop.set()
    thread.join(timeout=2)
    assert embedder.calls == [[[1]]]


def test_tokenizer_error_fails_only_that_job():
    queue = BatchQueue(ttl_seconds=30)
    now = time.monotonic()
    good = queue.try_submit(_row(), now=now)
    bad = queue.try_submit(_row((9,)), now=now)

    class _Count:
        def __init__(self) -> None:
            self.calls: list[list[list[int]]] = []

        def tokenize(self, texts: list[str]) -> list[list[int]]:
            raise AssertionError("tokenize")

        def embed(self, ids: list[list[int]]) -> list[list[float]]:
            if any(row == [9] for row in ids):
                raise RuntimeError("tokenize")
            self.calls.append([list(row) for row in ids])
            return [[0.5] for _row in ids]

        max_length = 2048

    embedder = _Count()
    stop = threading.Event()
    thread = threading.Thread(target=run_worker, args=(queue, embedder, stop))
    thread.start()
    assert good.future.result(timeout=2) == [0.5]
    assert str(bad.future.exception(timeout=1)) == "tokenize"
    stop.set()
    thread.join(timeout=2)
    assert embedder.calls == [[[1]]]
    assert not thread.is_alive()


def test_batch_tokenizes_once_then_falls_back_per_job():
    queue = BatchQueue(ttl_seconds=30)
    now = time.monotonic()
    good = queue.try_submit(_row(), now=now)
    bad = queue.try_submit(_row((2,)), now=now)
    tokenize_calls: list[list[str]] = []

    class _Batch:
        def __init__(self) -> None:
            self.calls: list[list[list[int]]] = []

        def tokenize(self, texts: list[str]) -> list[list[int]]:
            tokenize_calls.append(list(texts))
            raise RuntimeError("tokenize")

        def embed(self, ids: list[list[int]]) -> list[list[float]]:
            if len(ids) > 1 or any(row == [2] for row in ids):
                raise RuntimeError("tokenize")
            self.calls.append([list(row) for row in ids])
            return [[0.5] for _row in ids]

        max_length = 2048

    embedder = _Batch()
    stop = threading.Event()
    thread = threading.Thread(target=run_worker, args=(queue, embedder, stop))
    thread.start()
    assert good.future.result(timeout=2) == [0.5]
    assert str(bad.future.exception(timeout=1)) == "tokenize"
    stop.set()
    thread.join(timeout=2)
    assert tokenize_calls == []
    assert embedder.calls == [[[1]]]
    assert not thread.is_alive()


def test_retry_stamp_is_set_before_the_future_completes(monkeypatch):
    queue = BatchQueue(ttl_seconds=30)
    now = time.monotonic()
    good = queue.try_submit(_row(), now=now)
    bad = queue.try_submit(_row((2,)), now=now)
    stamps: list[int] = []
    batches: list[int] = []
    real_stamp = worker_mod._stamp
    real_assign = worker_mod._assign
    real_fail = worker_mod._fail

    def stamp(jobs, started):
        stamps.append(len(jobs))
        return real_stamp(jobs, started)

    def assign(batch, rows):
        job = batch[0]
        assert not job.future.done()
        assert stamps[-1] == 1
        assert job.embed_batch is not None
        assert job.embed_seconds is not None
        batches.append(job.embed_batch)
        return real_assign(batch, rows)

    def fail(job, exc):
        assert not job.future.done()
        assert stamps[-1] == 1
        assert job.embed_batch is not None
        assert job.embed_seconds is not None
        batches.append(job.embed_batch)
        return real_fail(job, exc)

    monkeypatch.setattr(worker_mod, "_stamp", stamp)
    monkeypatch.setattr(worker_mod, "_assign", assign)
    monkeypatch.setattr(worker_mod, "_fail", fail)

    class _Retry:
        def embed(self, ids: list[list[int]]) -> list[list[float]]:
            if len(ids) > 1 or any(row == [2] for row in ids):
                raise RuntimeError("batch")
            return [[1.0] for _row in ids]

        max_length = 2048

    stop = threading.Event()
    thread = threading.Thread(target=run_worker, args=(queue, _Retry(), stop))
    thread.start()
    assert good.future.result(timeout=2) == [1.0]
    assert str(bad.future.exception(timeout=1)) == "batch"
    stop.set()
    thread.join(timeout=2)
    assert batches[0] != batches[1]
    assert not thread.is_alive()


def test_retry_embeds_stored_ids_without_tokenizing_again():
    queue = BatchQueue(ttl_seconds=30)
    now = time.monotonic()
    first = queue.try_submit(_row(), now=now)
    second = queue.try_submit(_row(), now=now)
    tokenize_calls: list[list[str]] = []
    embed_calls: list[list[list[int]]] = []

    class _Retry:
        def tokenize(self, texts: list[str]) -> list[list[int]]:
            tokenize_calls.append(list(texts))
            return [[1] for _text in texts]

        def embed(self, ids: list[list[int]]) -> list[list[float]]:
            recorded = [list(row) for row in ids]
            embed_calls.append(recorded)
            if len(embed_calls) == 1:
                raise RuntimeError("batch")
            return [[1.0] for _row in recorded]

        max_length = 2048

    stop = threading.Event()
    thread = threading.Thread(target=run_worker, args=(queue, _Retry(), stop))
    thread.start()
    assert first.future.result(timeout=2) == [1.0]
    assert second.future.result(timeout=2) == [1.0]
    stop.set()
    thread.join(timeout=2)
    assert tokenize_calls == []
    assert embed_calls[1:] == [[[1]], [[1]]]
    assert not thread.is_alive()


def test_bad_id_row_fails_only_that_job():
    queue = BatchQueue(ttl_seconds=30)
    now = time.monotonic()
    good = queue.try_submit(_row(), now=now)
    bad = queue.try_submit(_row((2,)), now=now)

    class _Ids:
        def __init__(self) -> None:
            self.calls: list[list[list[int]]] = []

        def tokenize(self, texts: list[str]) -> list[list[int]]:
            raise AssertionError("tokenize")

        def embed(self, ids: list[list[int]]) -> list[list[float]]:
            if len(ids) > 1 or any(row == [2] for row in ids):
                raise TypeError("bad row")
            self.calls.append([list(row) for row in ids])
            return [[0.5] for _row in ids]

        max_length = 2048

    embedder = _Ids()
    stop = threading.Event()
    thread = threading.Thread(target=run_worker, args=(queue, embedder, stop))
    thread.start()
    assert good.future.result(timeout=2) == [0.5]
    assert isinstance(bad.future.exception(timeout=1), TypeError)
    stop.set()
    thread.join(timeout=2)
    assert embedder.calls == [[[1]]]
    assert not thread.is_alive()


def test_short_per_job_rows_fail_only_that_job():
    queue = BatchQueue(ttl_seconds=30)
    now = time.monotonic()
    good = queue.try_submit(_row(), now=now)
    bad = queue.try_submit(_row((2,)), now=now)

    class _ShortRows:
        def __init__(self) -> None:
            self.calls: list[list[list[int]]] = []

        def tokenize(self, texts: list[str]) -> list[list[int]]:
            raise AssertionError("tokenize")

        def embed(self, ids: list[list[int]]) -> list[list[float]]:
            if len(ids) > 1:
                raise RuntimeError("batch")
            if ids == [[2]]:
                return []
            self.calls.append([list(row) for row in ids])
            return [[0.5] for _row in ids]

        max_length = 2048

    embedder = _ShortRows()
    stop = threading.Event()
    thread = threading.Thread(target=run_worker, args=(queue, embedder, stop))
    thread.start()
    assert good.future.result(timeout=2) == [0.5]
    assert str(bad.future.exception(timeout=1)) == "expected 1 embeddings, got 0"
    stop.set()
    thread.join(timeout=2)
    assert embedder.calls == [[[1]]]
    assert not thread.is_alive()


def test_extra_per_job_rows_fail_only_that_job():
    queue = BatchQueue(ttl_seconds=30)
    now = time.monotonic()
    good = queue.try_submit(_row(), now=now)
    bad = queue.try_submit(_row((2,)), now=now)

    class _ExtraRows:
        def __init__(self) -> None:
            self.calls: list[list[list[int]]] = []

        def tokenize(self, texts: list[str]) -> list[list[int]]:
            raise AssertionError("tokenize")

        def embed(self, ids: list[list[int]]) -> list[list[float]]:
            if len(ids) > 1:
                raise RuntimeError("batch")
            if ids == [[2]]:
                return [[1], [1]]
            self.calls.append([list(row) for row in ids])
            return [[0.5] for _row in ids]

        max_length = 2048

    embedder = _ExtraRows()
    stop = threading.Event()
    thread = threading.Thread(target=run_worker, args=(queue, embedder, stop))
    thread.start()
    assert good.future.result(timeout=2) == [0.5]
    assert str(bad.future.exception(timeout=1)) == "expected 1 embeddings, got 2"
    stop.set()
    thread.join(timeout=2)
    assert embedder.calls == [[[1]]]
    assert not thread.is_alive()


def test_row_count_mismatch_does_not_embed_again():
    queue = BatchQueue(ttl_seconds=30)
    now = time.monotonic()
    first = queue.try_submit(_row(), now=now)
    second = queue.try_submit(_row(), now=now)
    calls = {"n": 0}

    class _Short:
        def tokenize(self, texts: list[str]) -> list[list[int]]:
            return [[1] for _text in texts]

        def embed(self, ids: list[list[int]]) -> list[list[float]]:
            calls["n"] += 1
            return []

        max_length = 2048

    stop = threading.Event()
    thread = threading.Thread(target=run_worker, args=(queue, _Short(), stop))
    thread.start()
    assert isinstance(first.future.exception(timeout=2), RuntimeError)
    assert isinstance(second.future.exception(timeout=1), RuntimeError)
    stop.set()
    thread.join(timeout=2)
    assert calls["n"] == 1
    assert not thread.is_alive()


def test_worker_continues_after_pop_batch_raises():
    queue = BatchQueue(ttl_seconds=30)
    real_pop = queue.pop_batch
    calls = {"n": 0}

    def pop(now: float):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("pop failed")
        return real_pop(now)

    queue.pop_batch = pop  # type: ignore[method-assign]
    job = queue.try_submit(_row(), now=time.monotonic())
    stop = threading.Event()
    embedder = _Embedder()
    thread = threading.Thread(target=run_worker, args=(queue, embedder, stop))
    thread.start()
    assert job.future.result(timeout=2) == [0.0]
    stop.set()
    thread.join(timeout=2)
    assert not thread.is_alive()


def test_worker_does_not_tokenize():
    queue = BatchQueue(ttl_seconds=30)
    job = queue.try_submit(_row((7, 8)), now=time.monotonic())
    calls = {"n": 0}

    class _Count:
        def tokenize(self, texts: list[str]) -> list[list[int]]:
            calls["n"] += 1
            return [[1] for _text in texts]

        def embed(self, ids: list[list[int]]) -> list[list[float]]:
            self.calls = [list(row) for row in ids]
            return [[1.0] for _row in ids]

        max_length = 2048

    embedder = _Count()
    stop = threading.Event()
    thread = threading.Thread(target=run_worker, args=(queue, embedder, stop))
    thread.start()
    assert job.future.result(timeout=2) == [1.0]
    stop.set()
    thread.join(timeout=2)
    assert calls["n"] == 0
    assert embedder.calls == [[7, 8]]
    assert not thread.is_alive()
