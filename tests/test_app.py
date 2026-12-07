import base64
import struct
import threading
import time
from collections.abc import Callable

import pytest
from starlette.testclient import TestClient

from mlx_router.app import create_app
from mlx_router.prepare import PreparedInput
from mlx_router.queue import BatchQueue
from mlx_router.worker import run_worker

MODEL = "mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ"


class _RecordingEmbedder:
    def __init__(self) -> None:
        self.calls: list[list[list[int]]] = []

    def tokenize(self, texts: list[str]) -> list[list[int]]:
        return [[1] for _text in texts]

    def embed(self, ids: list[list[int]]) -> list[list[float]]:
        self.calls.append([list(row) for row in ids])
        return [[0.25, 0.5] for _row in ids]

    max_length = 2048
    width = 2
    vocab_size = 100


def _start_worker(queue: BatchQueue, embedder: object | None = None):
    if embedder is None:
        embedder = _RecordingEmbedder()
    stop = threading.Event()
    thread = threading.Thread(target=run_worker, args=(queue, embedder, stop), daemon=True)
    thread.start()
    return embedder, stop, thread


def _client(
    queue: BatchQueue,
    embedder: object | None = None,
    *,
    created: int = 1_700_000_000,
    max_request_inputs: int = 2048,
    max_request_tokens: int = 300_000,
    adapt: Callable[[str], str] | None = None,
) -> TestClient:
    if embedder is None:
        embedder = _RecordingEmbedder()
    return TestClient(
        create_app(
            MODEL,
            queue,
            embedder,
            created,
            max_request_inputs=max_request_inputs,
            max_request_tokens=max_request_tokens,
            adapt=adapt,
        )
    )


def test_models_lists_configured_model():
    client = _client(BatchQueue(ttl_seconds=30))
    response = client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert body["data"][0]["id"] == MODEL
    assert body["data"][0]["object"] == "model"


def test_string_input_is_one_embedding():
    queue = BatchQueue(ttl_seconds=30)
    embedder, stop, thread = _start_worker(queue)
    try:
        response = _client(queue).post(
            "/v1/embeddings",
            json={"model": MODEL, "input": "ab"},
        )
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert body["model"] == MODEL
    assert len(body["data"]) == 1
    assert body["data"][0]["object"] == "embedding"
    assert body["data"][0]["index"] == 0
    assert body["data"][0]["embedding"] == [0.25, 0.5]
    assert body["usage"] == {"prompt_tokens": 1, "total_tokens": 1}
    assert embedder.calls == [[[1]]]


def test_token_id_input_is_rejected():
    queue = BatchQueue(ttl_seconds=30)
    calls: list[object] = []
    original = queue.try_submit

    def spy(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    queue.try_submit = spy  # type: ignore[method-assign]
    embedder, stop, thread = _start_worker(queue)
    try:
        response = _client(queue).post(
            "/v1/embeddings",
            json={"model": MODEL, "input": [100]},
        )
        time.sleep(0.02)
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 400
    body = response.json()
    assert body["error"]["type"] == "invalid_request_error"
    assert body["error"]["code"] == "invalid_input"
    assert body["error"]["param"] == "input"
    assert embedder.calls == []
    assert calls == []


def test_wrong_model_id():
    queue = BatchQueue(ttl_seconds=30)
    embedder, stop, thread = _start_worker(queue)
    try:
        response = _client(queue).post(
            "/v1/embeddings",
            json={"model": "other", "input": "ab"},
        )
        time.sleep(0.02)
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"
    assert response.json()["error"]["type"] == "invalid_request_error"
    assert response.json()["error"]["param"] == "model"
    assert embedder.calls == []


def test_list_input_preserves_order_and_index():
    queue = BatchQueue(ttl_seconds=30)
    embedder, stop, thread = _start_worker(queue)
    try:
        response = _client(queue).post(
            "/v1/embeddings",
            json={"model": MODEL, "input": ["aa", "bbb"]},
        )
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 200
    body = response.json()
    assert [item["index"] for item in body["data"]] == [0, 1]
    assert [item["embedding"] for item in body["data"]] == [[0.25, 0.5], [0.25, 0.5]]
    assert body["usage"] == {"prompt_tokens": 2, "total_tokens": 2}
    assert [row for call in embedder.calls for row in call] == [[1], [1]]


def test_busy_is_openai_429():
    queue = BatchQueue(ttl_seconds=30, max_requests=1)
    queue.try_submit(PreparedInput(ids=(1,)), now=0)
    response = _client(queue).post(
        "/v1/embeddings",
        json={"model": MODEL, "input": "ab"},
    )
    assert response.status_code == 429
    error = response.json()["error"]
    assert error["code"] == "rate_limit_exceeded"
    assert error["message"] == "server busy"
    assert error["type"] == "rate_limit_error"
    assert error["param"] is None
    assert queue.pop_batch(now=0)[0].ids == (1,)


def test_expired_request_is_408():
    queue = BatchQueue(ttl_seconds=30)
    client = _client(queue)
    result: dict = {}

    def go() -> None:
        result["response"] = client.post(
            "/v1/embeddings",
            json={"model": MODEL, "input": "ab"},
        )

    thread = threading.Thread(target=go)
    thread.start()
    deadline = time.monotonic() + 1
    while time.monotonic() < deadline and not queue._waiting:
        time.sleep(0.005)
    queue.pop_batch(time.monotonic() + 30)
    thread.join(timeout=2)
    assert result["response"].status_code == 408
    error = result["response"].json()["error"]
    assert error["type"] == "server_error"
    assert error["code"] == "timeout"
    assert error["param"] is None


def test_shutting_down_is_503():
    queue = BatchQueue(ttl_seconds=30)
    queue.close()
    response = _client(queue).post(
        "/v1/embeddings",
        json={"model": MODEL, "input": "ab"},
    )
    assert response.status_code == 503
    error = response.json()["error"]
    assert error["type"] == "server_error"
    assert error["code"] == "shutting_down"
    assert error["param"] is None


def test_embed_failure_is_openai_500():
    queue = BatchQueue(ttl_seconds=30)

    def fail_once() -> None:
        while True:
            batch = queue.pop_batch(time.monotonic())
            if batch:
                batch[0].future.set_exception(RuntimeError("secret /tmp/weights"))
                return
            time.sleep(0.005)

    thread = threading.Thread(target=fail_once, daemon=True)
    thread.start()
    response = _client(queue).post(
        "/v1/embeddings",
        json={"model": MODEL, "input": "ab"},
    )
    thread.join(timeout=2)
    assert response.status_code == 500
    assert response.json()["error"] == {
        "message": "embedding failed",
        "type": "server_error",
        "code": "internal_error",
        "param": None,
    }
    assert "Traceback" not in response.text
    assert "secret" not in response.text


def test_queue_empty_and_too_long_are_400_not_500():
    queue = BatchQueue(ttl_seconds=30, max_input_tokens=10)

    class _Tokens:
        def tokenize(self, texts: list[str]) -> list[list[int]]:
            return [[] if text == "empty" else [1, 2, 3] for text in texts]

        def embed(self, ids: list[list[int]]) -> list[list[float]]:
            raise AssertionError("embed")

        max_length = 2
        width = 2
        vocab_size = 100

    embedder = _Tokens()
    _embedder, stop, thread = _start_worker(queue, embedder)
    client = _client(queue, embedder)
    try:
        empty = client.post("/v1/embeddings", json={"model": MODEL, "input": "empty"})
        too_long = client.post("/v1/embeddings", json={"model": MODEL, "input": "long"})
    finally:
        stop.set()
        thread.join(timeout=2)
    assert empty.status_code == 400
    error = empty.json()["error"]
    assert error["code"] == "empty_input"
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "input"
    assert too_long.status_code == 400
    error = too_long.json()["error"]
    assert error["code"] == "context_length_exceeded"
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "input"


def test_body_over_4_mib_is_400():
    queue = BatchQueue(ttl_seconds=30)
    calls: list[object] = []
    original = queue.try_submit

    def spy(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    queue.try_submit = spy  # type: ignore[method-assign]
    response = _client(queue).post(
        "/v1/embeddings",
        content=b'{"model":"%s","input":"ab"}' % MODEL.encode() + (b" " * (4 * 1024 * 1024)),
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "request_too_large"
    assert response.json()["error"]["param"] is None
    assert calls == []


def test_request_input_cap():
    queue = BatchQueue(ttl_seconds=30)
    response = _client(queue, max_request_inputs=2).post(
        "/v1/embeddings",
        json={"model": MODEL, "input": ["a", "b", "c"]},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "too_many_inputs"
    assert response.json()["error"]["param"] == "input"
    assert queue.pop_batch(time.monotonic()) == []


def test_waiting_does_not_block_a_second_request():
    queue = BatchQueue(ttl_seconds=30, max_requests=2)
    client = _client(queue)
    started = threading.Barrier(2)
    done: list = []

    def go(text: str) -> None:
        started.wait(timeout=2)
        done.append(client.post("/v1/embeddings", json={"model": MODEL, "input": text}))

    threads = [threading.Thread(target=go, args=(text,)) for text in ("aa", "bb")]
    for thread in threads:
        thread.start()
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and len(queue._waiting) < 2:
        time.sleep(0.005)
    assert len(queue._waiting) == 2
    for job in queue.pop_batch(time.monotonic()):
        job.future.set_result([0.25, 0.5])
    for thread in threads:
        thread.join(timeout=2)
    assert sorted(response.status_code for response in done) == [200, 200]


def test_split_rejected_when_queue_is_full_leaves_queue_unchanged():
    queue = BatchQueue(
        ttl_seconds=30,
        max_requests=1,
    )
    queue.try_submit(PreparedInput(ids=(1,)), now=0)
    response = _client(queue).post(
        "/v1/embeddings",
        json={"model": MODEL, "input": ["ab", "cd"]},
    )
    assert response.status_code == 429
    error = response.json()["error"]
    assert error["code"] == "rate_limit_exceeded"
    assert error["type"] == "rate_limit_error"
    assert error["param"] is None
    assert [job.ids for job in queue.pop_batch(now=0)] == [(1,)]


def test_input_list_over_batch_cap_is_split_in_order():
    queue = BatchQueue(ttl_seconds=30)
    embedder, stop, thread = _start_worker(queue)
    texts = ["ab", "cd", "ef", "gh", "ij"]
    try:
        response = _client(queue).post(
            "/v1/embeddings",
            json={"model": MODEL, "input": texts},
        )
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 200
    body = response.json()
    assert [item["index"] for item in body["data"]] == [0, 1, 2, 3, 4]
    assert [item["embedding"] for item in body["data"]] == [[0.25, 0.5]] * 5
    assert [row for call in embedder.calls for row in call] == [[1]] * 5
    assert queue.pop_batch(now=0) == []


def test_item_cap_splits_three_texts_into_two_and_one():
    queue = BatchQueue(ttl_seconds=30, batch_max_items=2)
    embedder, stop, thread = _start_worker(queue)
    try:
        response = _client(queue).post(
            "/v1/embeddings",
            json={"model": MODEL, "input": ["a", "b", "c"]},
        )
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 200
    assert [row for call in embedder.calls for row in call] == [[1], [1], [1]]
    assert all(len(call) <= 2 for call in embedder.calls)
    indexes = [item["index"] for item in response.json()["data"]]
    assert indexes == [0, 1, 2]


def test_tokenizer_long_text_is_400_and_not_embedded():
    queue = BatchQueue(ttl_seconds=30, max_input_tokens=2048)
    submitted: list[object] = []
    original = queue.try_submit

    def spy(*args, **kwargs):
        submitted.append(args)
        return original(*args, **kwargs)

    queue.try_submit = spy  # type: ignore[method-assign]

    class _Count:
        def __init__(self) -> None:
            self.calls: list[list[list[int]]] = []

        def tokenize(self, texts: list[str]) -> list[list[int]]:
            return [[0] * 3000 if text == "long" else [1] for text in texts]

        def embed(self, ids: list[list[int]]) -> list[list[float]]:
            self.calls.append([list(row) for row in ids])
            return [[0.25, 0.5] for _row in ids]

        max_length = 8192
        width = 2
        vocab_size = 100

    embedder = _Count()
    stop = threading.Event()
    thread = threading.Thread(target=run_worker, args=(queue, embedder, stop))
    thread.start()
    try:
        response = _client(queue, embedder).post(
            "/v1/embeddings",
            json={"model": MODEL, "input": "long"},
        )
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "context_length_exceeded"
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "input"
    assert embedder.calls == []
    assert submitted == []


def test_empty_and_too_long_are_400():
    queue = BatchQueue(ttl_seconds=30, max_input_tokens=2)
    client = _client(queue)
    empty = client.post("/v1/embeddings", json={"model": MODEL, "input": ""})
    missing = client.post("/v1/embeddings", json={"model": MODEL})
    too_long = client.post(
        "/v1/embeddings",
        json={"model": MODEL, "input": [0, 1, 2]},
    )
    assert empty.status_code == 400
    assert empty.json()["error"]["code"] == "empty_input"
    assert empty.json()["error"]["param"] == "input"
    assert missing.status_code == 400
    assert missing.json()["error"]["code"] == "invalid_input"
    assert missing.json()["error"]["param"] == "input"
    array_body = client.post(
        "/v1/embeddings",
        content=b"[1, 2, 3]",
        headers={"content-type": "application/json"},
    )
    assert array_body.status_code == 400
    assert array_body.json()["error"]["code"] == "invalid_input"
    assert array_body.json()["error"]["param"] is None
    assert too_long.status_code == 400
    assert too_long.json()["error"]["code"] == "context_length_exceeded"
    assert too_long.json()["error"]["type"] == "invalid_request_error"
    assert too_long.json()["error"]["param"] == "input"
    assert queue.pop_batch(now=0) == []


def test_row_under_the_input_cap_is_not_context_length_exceeded():
    queue = BatchQueue(ttl_seconds=30, max_input_tokens=8192)

    class _Long(_RecordingEmbedder):
        max_length = 8192

        def tokenize(self, texts: list[str]) -> list[list[int]]:
            return [[1] * 3000 for _text in texts]

    embedder = _Long()
    _embedder, stop, thread = _start_worker(queue, embedder)
    try:
        response = _client(queue, embedder).post(
            "/v1/embeddings",
            json={"model": MODEL, "input": "abcdefgh"},
        )
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 200
    assert embedder.calls == [[[1] * 3000]]


def test_later_group_waits_for_a_slot_and_returns_every_vector():
    queue = BatchQueue(
        ttl_seconds=5,
        max_requests=1,
    )
    client = _client(queue)
    entered = threading.Event()
    real_wait = queue._space.wait

    def wait(timeout=None):
        entered.set()
        return real_wait(timeout)

    queue._space.wait = wait
    result: dict = {}

    def post() -> None:
        result["response"] = client.post(
            "/v1/embeddings",
            json={"model": MODEL, "input": ["ab", "cd"]},
        )

    def serve() -> None:
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if queue._waiting and queue._waiting[0][0].ids == (1,):
                break
            time.sleep(0.005)
        first = queue.pop_batch(time.monotonic())
        queue.try_submit(PreparedInput(ids=(9,)), time.monotonic())
        first[0].future.set_result([0.25, 0.5])
        assert entered.wait(timeout=2)
        time.sleep(0.02)
        busy = client.post("/v1/embeddings", json={"model": MODEL, "input": "zz"})
        result["busy"] = busy.status_code
        assert queue.pop_batch(time.monotonic())[0].ids == (9,)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if queue._waiting and queue._waiting[0][0].ids == (1,):
                break
            time.sleep(0.005)
        second = queue.pop_batch(time.monotonic())
        second[0].future.set_result([0.25, 0.5])

    poster = threading.Thread(target=post)
    server = threading.Thread(target=serve)
    poster.start()
    server.start()
    poster.join(timeout=4)
    server.join(timeout=4)
    assert result["busy"] == 429
    response = result["response"]
    assert response.status_code == 200
    assert [item["embedding"] for item in response.json()["data"]] == [[0.25, 0.5], [0.25, 0.5]]
    assert [item["index"] for item in response.json()["data"]] == [0, 1]


def test_later_group_expires_with_408_and_is_not_queued(monkeypatch: pytest.MonkeyPatch):
    queue = BatchQueue(
        ttl_seconds=30,
        max_requests=1,
    )
    client = _client(queue)
    result: dict = {}

    def post() -> None:
        result["response"] = client.post(
            "/v1/embeddings",
            json={"model": MODEL, "input": ["ab", "cd"]},
        )

    def serve() -> None:
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if queue._waiting and queue._waiting[0][0].ids == (1,):
                break
            time.sleep(0.005)
        first = queue.pop_batch(time.monotonic())
        queue.try_submit(PreparedInput(ids=(9,)), time.monotonic())
        frozen = first[0].deadline + 1
        monkeypatch.setattr("mlx_router.queue.time.monotonic", lambda: frozen)
        first[0].future.set_result([0.25, 0.5])

    poster = threading.Thread(target=post)
    server = threading.Thread(target=serve)
    poster.start()
    server.start()
    poster.join(timeout=3)
    server.join(timeout=3)
    assert result["response"].status_code == 408
    assert result["response"].json()["error"]["code"] == "timeout"
    assert "data" not in result["response"].json()
    queued = [job.ids for job, _tokens in queue._waiting]
    assert queued == [(9,)]
    assert (1,) not in queued


def test_later_group_shutdown_is_503():
    queue = BatchQueue(
        ttl_seconds=5,
        max_requests=1,
    )
    client = _client(queue)
    entered = threading.Event()
    real_wait = queue._space.wait

    def wait(timeout=None):
        entered.set()
        return real_wait(timeout)

    queue._space.wait = wait
    result: dict = {}

    def post() -> None:
        result["response"] = client.post(
            "/v1/embeddings",
            json={"model": MODEL, "input": ["ab", "cd"]},
        )

    def serve() -> None:
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if queue._waiting and queue._waiting[0][0].ids == (1,):
                break
            time.sleep(0.005)
        first = queue.pop_batch(time.monotonic())
        queue.try_submit(PreparedInput(ids=(9,)), time.monotonic())
        first[0].future.set_result([0.25, 0.5])
        assert entered.wait(timeout=2)
        queue.close()

    poster = threading.Thread(target=post)
    server = threading.Thread(target=serve)
    poster.start()
    server.start()
    poster.join(timeout=3)
    server.join(timeout=3)
    assert result["response"].status_code == 503
    assert result["response"].json()["error"]["code"] == "shutting_down"
    assert result["response"].json()["error"]["param"] is None


def test_models_created_and_owned_by():
    response = _client(BatchQueue(ttl_seconds=30)).get("/v1/models")
    assert response.json()["data"][0]["created"] == 1_700_000_000
    assert response.json()["data"][0]["owned_by"] == "mlx-router"


def test_token_ids_skip_tokenize_and_keep_the_row():
    queue = BatchQueue(ttl_seconds=30)

    class _Ids(_RecordingEmbedder):
        def __init__(self) -> None:
            super().__init__()
            self.tokenize_calls = 0

        def tokenize(self, texts: list[str]) -> list[list[int]]:
            self.tokenize_calls += 1
            return [[1] for _text in texts]

    embedder = _Ids()
    _embedder, stop, thread = _start_worker(queue, embedder)
    try:
        response = _client(queue, embedder).post(
            "/v1/embeddings",
            json={"model": MODEL, "input": [1, 2, 3]},
        )
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 200
    assert embedder.tokenize_calls == 0
    assert embedder.calls == [[[1, 2, 3]]]
    assert response.json()["usage"] == {"prompt_tokens": 3, "total_tokens": 3}


def test_usage_and_the_queue_both_count_the_end_token():
    queue = BatchQueue(ttl_seconds=30)
    seen: list[PreparedInput] = []
    original = queue.submit

    def spy(items, now, abort=None):
        seen.extend(items)
        return original(items, now, abort)

    queue.submit = spy  # type: ignore[method-assign]

    class _End(_RecordingEmbedder):
        def tokenize(self, texts: list[str]) -> list[list[int]]:
            return [[7, 99] for _text in texts]

    embedder = _End()
    _embedder, stop, thread = _start_worker(queue, embedder)
    try:
        response = _client(queue, embedder).post(
            "/v1/embeddings",
            json={"model": MODEL, "input": "ab"},
        )
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 200
    assert response.json()["usage"]["prompt_tokens"] == 2
    assert seen[0].ids == (7, 99)


def test_dimensions_one_normalizes_the_prefix():
    queue = BatchQueue(ttl_seconds=30)

    class _Prefix(_RecordingEmbedder):
        def embed(self, ids: list[list[int]]) -> list[list[float]]:
            return [[0.6, 0.8] for _row in ids]

    embedder = _Prefix()
    _embedder, stop, thread = _start_worker(queue, embedder)
    try:
        response = _client(queue, embedder).post(
            "/v1/embeddings",
            json={"model": MODEL, "input": "ab", "dimensions": 1},
        )
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 200
    assert response.json()["data"][0]["embedding"] == [1.0]


def test_dimensions_equal_to_width_keeps_the_vector():
    queue = BatchQueue(ttl_seconds=30)

    class _Wide(_RecordingEmbedder):
        def embed(self, ids: list[list[int]]) -> list[list[float]]:
            return [[3.0, 4.0] for _row in ids]

    embedder = _Wide()
    _embedder, stop, thread = _start_worker(queue, embedder)
    try:
        response = _client(queue, embedder).post(
            "/v1/embeddings",
            json={"model": MODEL, "input": "ab", "dimensions": 2},
        )
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 200
    assert response.json()["data"][0]["embedding"] == [3.0, 4.0]


def test_base64_encoding_on_the_wire():
    queue = BatchQueue(ttl_seconds=30)

    class _B64(_RecordingEmbedder):
        def embed(self, ids: list[list[int]]) -> list[list[float]]:
            return [[1.0, -2.0] for _row in ids]

    embedder = _B64()
    _embedder, stop, thread = _start_worker(queue, embedder)
    try:
        response = _client(queue, embedder).post(
            "/v1/embeddings",
            json={"model": MODEL, "input": "ab", "encoding_format": "base64"},
        )
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 200
    decoded = base64.b64decode(response.json()["data"][0]["embedding"])
    assert decoded == struct.pack("<ff", 1.0, -2.0)


def test_old_character_estimate_does_not_reject_short_ids():
    queue = BatchQueue(ttl_seconds=30, max_input_tokens=8)

    class _Short(_RecordingEmbedder):
        def tokenize(self, texts: list[str]) -> list[list[int]]:
            return [[1] for _text in texts]

    embedder = _Short()
    _embedder, stop, thread = _start_worker(queue, embedder)
    try:
        response = _client(queue, embedder).post(
            "/v1/embeddings",
            json={"model": MODEL, "input": "a" * 40},
        )
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 200
    assert embedder.calls == [[[1]]]


def test_request_token_cap_does_not_queue():
    queue = BatchQueue(ttl_seconds=30)
    calls: list[object] = []
    original = queue.try_submit

    def spy(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    queue.try_submit = spy  # type: ignore[method-assign]

    class _Wide(_RecordingEmbedder):
        def tokenize(self, texts: list[str]) -> list[list[int]]:
            return [[1] * 10 for _text in texts]

    response = _client(queue, _Wide(), max_request_tokens=9).post(
        "/v1/embeddings",
        json={"model": MODEL, "input": "ab"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "too_many_tokens"
    assert response.json()["error"]["param"] == "input"
    assert calls == []


class _Texts:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def tokenize(self, texts: list[str]) -> list[list[int]]:
        self.texts.extend(texts)
        return [[1] for _text in texts]

    def embed(self, ids: list[list[int]]) -> list[list[float]]:
        return [[0.25, 0.5] for _row in ids]

    max_length = 2048
    width = 2
    vocab_size = 100


def _driven(queue: BatchQueue, task: str):
    from mlx_router.socraticode import adapter_for

    embedder = _Texts()
    stop = threading.Event()
    thread = threading.Thread(target=run_worker, args=(queue, embedder, stop), daemon=True)
    thread.start()
    client = _client(queue, embedder, adapt=adapter_for("socraticode", task))
    return embedder, stop, thread, client


def test_socraticode_driver_rewrites_before_queue_and_keeps_order():
    task = "Given a code search query, retrieve relevant code snippets that answer the query"
    queue = BatchQueue(ttl_seconds=30)
    embedder, stop, thread, client = _driven(queue, task)
    inputs = [
        "search_query: how does the queue split",
        "search_document: src/mlx_router/queue.py\ndef split",
        "raw chunk",
    ]
    try:
        response = client.post("/v1/embeddings", json={"model": MODEL, "input": inputs})
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 200
    body = response.json()
    assert [row["index"] for row in body["data"]] == [0, 1, 2]
    expected = [
        f"Instruct: {task}\nQuery:how does the queue split",
        "src/mlx_router/queue.py\ndef split",
        "raw chunk",
    ]
    assert embedder.texts == expected
    assert body["usage"] == {"prompt_tokens": 3, "total_tokens": 3}


def test_document_prefix_alone_is_empty_input():
    from mlx_router.socraticode import adapter_for

    queue = BatchQueue(ttl_seconds=30)
    client = _client(queue, _Texts(), adapt=adapter_for("socraticode", "code"))
    response = client.post(
        "/v1/embeddings",
        json={"model": MODEL, "input": "search_document: "},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "empty_input"
    assert queue.pop_batch(now=0) == []


def test_query_prefix_alone_is_embedded():
    queue = BatchQueue(ttl_seconds=30)
    embedder, stop, thread, client = _driven(queue, "code")
    try:
        response = client.post(
            "/v1/embeddings",
            json={"model": MODEL, "input": "search_query: "},
        )
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 200
    assert embedder.texts == ["Instruct: code\nQuery:"]


def test_rewrite_over_the_input_cap_is_context_length_exceeded():
    from mlx_router.socraticode import adapter_for

    queue = BatchQueue(ttl_seconds=30, max_input_tokens=5)

    class _Over(_Texts):
        def tokenize(self, texts: list[str]) -> list[list[int]]:
            self.texts.extend(texts)
            return [[1] * 6 for _text in texts]

    client = _client(queue, _Over(), adapt=adapter_for("socraticode", "code"))
    response = client.post(
        "/v1/embeddings",
        json={"model": MODEL, "input": "search_query: hi"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "context_length_exceeded"
    assert queue.pop_batch(now=0) == []


def test_without_driver_leaves_prefixed_input_unchanged():
    queue = BatchQueue(ttl_seconds=30)
    embedder = _Texts()
    stop = threading.Event()
    thread = threading.Thread(target=run_worker, args=(queue, embedder, stop), daemon=True)
    thread.start()
    client = _client(queue, embedder)
    try:
        response = client.post(
            "/v1/embeddings",
            json={"model": MODEL, "input": "search_query: x"},
        )
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 200
    assert embedder.texts == ["search_query: x"]


def test_driver_leaves_token_ids_unchanged():
    from mlx_router.socraticode import adapter_for

    queue = BatchQueue(ttl_seconds=30)

    class _Ids(_RecordingEmbedder):
        def __init__(self) -> None:
            super().__init__()
            self.tokenize_calls = 0

        def tokenize(self, texts: list[str]) -> list[list[int]]:
            self.tokenize_calls += 1
            return [[1] for _text in texts]

    embedder = _Ids()
    _embedder, stop, thread = _start_worker(queue, embedder)
    try:
        response = _client(
            queue,
            embedder,
            adapt=adapter_for("socraticode", "code"),
        ).post(
            "/v1/embeddings",
            json={"model": MODEL, "input": [1, 2, 3]},
        )
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 200
    assert embedder.tokenize_calls == 0
    assert embedder.calls == [[[1, 2, 3]]]


def test_same_bucket_rows_share_the_first_forward():
    queue = BatchQueue(ttl_seconds=30, max_input_tokens=2048)

    class _Lengths(_RecordingEmbedder):
        def tokenize(self, texts: list[str]) -> list[list[int]]:
            lengths = {"short": 10, "long": 100, "also": 12}
            return [[1] * lengths[text] for text in texts]

    embedder = _Lengths()
    _embedder, stop, thread = _start_worker(queue, embedder)
    try:
        response = _client(queue, embedder).post(
            "/v1/embeddings",
            json={"model": MODEL, "input": ["short", "long", "also"]},
        )
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 200
    assert [item["index"] for item in response.json()["data"]] == [0, 1, 2]
    assert embedder.calls == [[[1] * 10, [1] * 12], [[1] * 100]]
