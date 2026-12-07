import json
import threading
import time
from concurrent.futures import Future

from starlette.testclient import TestClient

from mlx_router.analytics import (
    MetalSampler,
    append_jsonl,
    classify_input,
    embed_stderr,
    metal_record,
    package_dir,
)
from mlx_router.app import create_app
from mlx_router.queue import BatchQueue, Job, request_timing
from mlx_router.worker import run_worker
from test_app import _start_worker


def test_package_dir_matches_the_shared_slug(tmp_path):
    found = package_dir("/tmp/foo/../proj", "mlx-community/Qwen3-Embedding-4B-4bit-DWQ", tmp_path)
    assert found == tmp_path / "proj-29ccbcbc" / "mlx-community__Qwen3-Embedding-4B-4bit-DWQ"


def test_package_dir_stays_under_root_for_the_filesystem_root(tmp_path):
    assert package_dir("/", "org/model", tmp_path) == tmp_path / "root-8a5edab2" / "org__model"


def test_classify_query_document_context_and_other():
    assert classify_input("search_query: how does lock work") == ("query", None)
    assert classify_input("search_document: src/a.kt\nfun a()") == ("document", "src/a.kt")
    assert classify_input("search_document: src\\a.kt\nfun a()") == ("document", "src/a.kt")
    assert classify_input("search_document: context:schema:db.sql\nCREATE") == (
        "context",
        "context:schema:db.sql",
    )
    assert classify_input("search_document: fun a()") == ("document", None)
    assert classify_input("search_query:foo") == ("other", None)
    assert classify_input("plain") == ("other", None)


def test_append_jsonl_keeps_earlier_lines(tmp_path):
    path = tmp_path / "embeddings.jsonl"
    append_jsonl(path, {"n": 1})
    append_jsonl(path, {"n": 2})
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows == [{"n": 1}, {"n": 2}]


def test_embed_stderr_uses_dash_for_missing_numbers():
    assert (
        embed_stderr("document", 2, 40, 3, 11, 200)
        == "embed kind=document inputs=2 tokens=40 queue_wait_ms=3 forward_ms=11 status=200"
    )
    assert (
        embed_stderr("other", None, None, None, None, 400)
        == "embed kind=other inputs=- tokens=- queue_wait_ms=- forward_ms=- status=400"
    )


def test_metal_record_fields():
    row = metal_record("org/model", 10, 4, 12)
    assert row["model"] == "org/model"
    assert row["active_bytes"] == 10
    assert row["cache_bytes"] == 4
    assert row["peak_bytes"] == 12
    assert row["ts"].endswith("Z")


def test_metal_sampler_stops(tmp_path):
    calls = {"n": 0}

    def sample():
        calls["n"] += 1
        return (1, 2, 3)

    sampler = MetalSampler.start(tmp_path / "metal.jsonl", "org/model", sample, interval=0.01)
    sampler.stop()
    stopped_at = calls["n"]
    assert stopped_at >= 1
    time.sleep(0.05)
    assert calls["n"] == stopped_at
    assert (tmp_path / "metal.jsonl").read_text().count("\n") == stopped_at


def test_metal_probe_error_does_not_stop_sampling(tmp_path, capsys):
    calls = {"n": 0}

    def sample():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("probe broke")
        return (4, 5, 6)

    sampler = MetalSampler.start(tmp_path / "metal.jsonl", "org/model", sample, interval=0.01)
    try:
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and calls["n"] < 2:
            time.sleep(0.01)
    finally:
        sampler.stop()
    assert calls["n"] >= 2
    rows = [json.loads(line) for line in (tmp_path / "metal.jsonl").read_text().splitlines()]
    assert rows and rows[0]["active_bytes"] == 4
    assert "metal sample failed: probe broke" in capsys.readouterr().err


def test_metal_append_oserror_is_logged_and_sampling_continues(tmp_path, monkeypatch, capsys):
    calls = {"n": 0}

    def sample():
        calls["n"] += 1
        return (1, 2, 3)

    def append(path, record):
        if calls["n"] == 1:
            raise OSError("disk")
        append_jsonl(path, record)

    monkeypatch.setattr("mlx_router.analytics.append_jsonl", append)
    sampler = MetalSampler.start(tmp_path / "metal.jsonl", "org/model", sample, interval=0.01)
    try:
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and calls["n"] < 2:
            time.sleep(0.01)
    finally:
        sampler.stop()
    assert calls["n"] >= 2
    assert (tmp_path / "metal.jsonl").read_text().count("\n") >= 1
    assert "analytics append failed: disk" in capsys.readouterr().err


MODEL = "mlx-community/Qwen3-Embedding-4B-4bit-DWQ"
PROJECT = "/tmp/proj"


class _LocalEmbedder:
    def tokenize(self, texts: list[str]) -> list[list[int]]:
        return [[1] for _text in texts]

    def embed(self, ids: list[list[int]]) -> list[list[float]]:
        return [[0.25, 0.5] for _row in ids]

    max_length = 2048
    width = 2
    vocab_size = 100


def _post(tmp_path, monkeypatch, content, *, adapt=None):
    monkeypatch.setenv("MLX_ROUTER_ANALYTICS_ROOT", str(tmp_path))
    queue = BatchQueue(ttl_seconds=30)
    embedder = _LocalEmbedder()
    stop = threading.Event()
    thread = threading.Thread(target=run_worker, args=(queue, embedder, stop), daemon=True)
    thread.start()
    app = create_app(
        MODEL,
        queue,
        embedder,
        1_700_000_000,
        max_request_inputs=2048,
        max_request_tokens=300_000,
        adapt=adapt,
        analytics=(PROJECT, MODEL),
    )
    try:
        return TestClient(app).post("/v1/embeddings", **content)
    finally:
        stop.set()
        thread.join(timeout=2)


def _rows(tmp_path):
    return (package_dir(PROJECT, MODEL, tmp_path) / "embeddings.jsonl").read_text()


def test_document_request_appends_one_line_and_stderr(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MLX_ROUTER_ANALYTICS_ROOT", str(tmp_path))
    # POST {"model": MODEL, "input": "search_document: src/a.kt\nfun a()"}
    response = _post(
        tmp_path,
        monkeypatch,
        {"json": {"model": MODEL, "input": "search_document: src/a.kt\nfun a()"}},
    )
    assert response.status_code == 200
    row = json.loads(_rows(tmp_path))
    assert row["kind"] == "document"
    assert row["files"] == ["src/a.kt"]
    assert row["inputs"] == 1
    assert row["tokens"] == 1
    assert row["status"] == 200
    assert row["error"] is None
    assert row["model"] == MODEL
    assert row["project"] == PROJECT
    assert row["queue_wait_ms"] >= 0
    assert row["forward_ms"] >= 0
    assert "embed kind=document inputs=1 tokens=1" in capsys.readouterr().err


def test_request_class_is_taken_before_the_driver_rewrite(tmp_path, monkeypatch):
    monkeypatch.setenv("MLX_ROUTER_ANALYTICS_ROOT", str(tmp_path))
    # create_app(..., adapt=lambda _text: "rewritten", analytics=("/tmp/proj", MODEL))
    # POST input "search_query: lock"
    response = _post(
        tmp_path,
        monkeypatch,
        {"json": {"model": MODEL, "input": "search_query: lock"}},
        adapt=lambda _text: "rewritten",
    )
    assert response.status_code == 200
    row = json.loads(_rows(tmp_path))
    assert row["kind"] == "query"
    assert row["files"] == []
    raw = _rows(tmp_path)
    assert "lock" not in raw
    assert "rewritten" not in raw


def test_mixed_kinds_are_other_and_keep_every_file(tmp_path, monkeypatch):
    monkeypatch.setenv("MLX_ROUTER_ANALYTICS_ROOT", str(tmp_path))
    # POST input [
    #   "search_document: src/a.kt\nfun a()",
    #   "search_query: lock",
    #   "search_document: src/a.kt\nfun a()",
    # ]
    response = _post(
        tmp_path,
        monkeypatch,
        {
            "json": {
                "model": MODEL,
                "input": [
                    "search_document: src/a.kt\nfun a()",
                    "search_query: lock",
                    "search_document: src/a.kt\nfun a()",
                ],
            }
        },
    )
    assert response.status_code == 200
    row = json.loads(_rows(tmp_path))
    assert row["kind"] == "other"
    assert row["files"] == ["src/a.kt"]
    assert row["inputs"] == 3
    assert row["tokens"] == 3


def test_invalid_json_still_appends(tmp_path, monkeypatch):
    monkeypatch.setenv("MLX_ROUTER_ANALYTICS_ROOT", str(tmp_path))
    # POST data=b"{" with content-type application/json
    response = _post(
        tmp_path,
        monkeypatch,
        {"content": b"{", "headers": {"content-type": "application/json"}},
    )
    assert response.status_code == 400
    row = json.loads(_rows(tmp_path))
    assert row["kind"] == "other"
    assert row["files"] == []
    assert row["inputs"] is None
    assert row["tokens"] is None
    assert row["queue_wait_ms"] is None
    assert row["forward_ms"] is None
    assert row["status"] == 400
    assert row["error"] == "invalid_input"


def test_append_failure_keeps_the_http_status(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MLX_ROUTER_ANALYTICS_ROOT", str(tmp_path))
    package = package_dir(PROJECT, MODEL, tmp_path)
    package.parent.mkdir(parents=True)
    package.write_text("not a directory")
    # POST a document string
    response = _post(
        tmp_path,
        monkeypatch,
        {"json": {"model": MODEL, "input": "search_document: src/a.kt\nfun a()"}},
    )
    assert response.status_code == 200
    assert "analytics append failed:" in capsys.readouterr().err


def test_no_analytics_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("MLX_ROUTER_ANALYTICS_ROOT", str(tmp_path))
    queue = BatchQueue(ttl_seconds=30)
    embedder, stop, thread = _start_worker(queue)
    try:
        client = TestClient(
            create_app(
                MODEL,
                queue,
                embedder,
                1_700_000_000,
                max_request_inputs=2048,
                max_request_tokens=300_000,
            )
        )
        response = client.post("/v1/embeddings", json={"model": MODEL, "input": "search_query: x"})
        bad = client.post(
            "/v1/embeddings", content=b"{", headers={"content-type": "application/json"}
        )
    finally:
        stop.set()
        thread.join(timeout=2)
    assert response.status_code == 200
    assert bad.status_code == 400
    assert "embed " not in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_request_timing_sums_each_batch_once():
    def job(started, batch, seconds):
        return Job(
            ids=(1,),
            deadline=0,
            future=Future(),
            enqueued_at=10.0,
            embed_started=started,
            embed_batch=batch,
            embed_seconds=seconds,
        )

    jobs = [job(10.0042, 1, 0.0101), job(10.0042, 1, 0.0101), job(10.0099, 2, 0.0204)]
    assert request_timing(jobs) == (10, 30)
    assert request_timing([job(None, None, None)]) == (None, None)
