# MLX embeddings server Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A single-process OpenAI-compatible embeddings server that loads one MLX model, batches queued requests into one forward, and stays inside a hard memory cap.

**Architecture:** CLI parses a required model and an embeddings-only mode. A file lock refuses a second process. Weights are resolved from the Hugging Face cache and rejected before MLX load if they exceed the budget. HTTP handlers only enqueue. One worker gathers a batch for about 20 ms and calls the embedder once. Ctrl-C stops accepts, finishes the current batch, fails what is still queued, unloads the model, and exits.

**Tech Stack:** Python 3.11, Starlette, uvicorn, mlx, mlx-embeddings, huggingface_hub, pytest.

**Spec:** `docs/superpowers/specs/2026-12-07-mlx-embeddings-design.md`

## Global Constraints

- `--mode` accepts only `embeddings`. There is no chat endpoint and no second model in memory.
- `--model` is required. The API model id is that Hugging Face id. No default model.
- Experimental model is `mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ` (about 335 MB, width 1024). Do not truncate vectors.
- `--ttl` default is 30 seconds, measured from accept time. It expires queued requests only. It does not cancel an in-flight forward and does not unload the model.
- `--max-memory-gb` default is 4. If safetensors bytes exceed that budget, exit before MLX load.
- After a successful budget check, call `mx.set_memory_limit` with the budget and `mx.set_cache_limit` with 256 MiB.
- Default cache directory is `~/.cache/huggingface`. A later start with the same model must not download again.
- The queue is in memory. No database. Overflow answers busy and does not keep the body. Expired and shutdown requests are not computed. The client retries.
- One worker, one forward per batch. Do not run parallel forwards.
- Bind `127.0.0.1` only. Default port is 8081.
- A second process exits without loading a model. The lock file is `~/.local/state/mlx-router/instance.lock`.
- Ctrl-C: stop accepting, finish the current batch, fail the rest, unload, clear the MLX cache, exit 0.
- SocratiCode reads `POST /v1/embeddings` and `data[].embedding`. Keep the OpenAI list shape.

## Review Focus

- A JSON string in `input` is one text, not a list of characters. Pinned by `test_string_input_is_one_embedding` in Task 6.
- `input` as token ids is rejected and the embedder is not called. Pinned by `test_token_id_input_is_rejected` in Task 6.
- A request model id other than the configured id returns model-not-found and does not embed. Pinned by `test_wrong_model_id` in Task 6.
- A queued request past TTL fails and is absent from the batch; a request already handed to the worker is still embedded. Pinned by `test_ttl_drops_queued_request_only` in Task 5.
- Safetensors larger than the budget abort before `mlx_embeddings.load`. Pinned by `test_oversized_weights_do_not_load` in Task 3.

---

### Task 1: CLI config

**Files:**
- Create: `pyproject.toml`
- Create: `src/mlx_router/cli.py`
- Create: `tests/test_cli.py`

**Interfaces:**
- Consumes: nothing
- Produces: `Config` and `parse_args(argv: list[str]) -> Config`. Fields: `mode: str`, `model: str`, `max_memory_gb: float`, `ttl_seconds: float`, `port: int`, `cache_dir: Path`. Defaults: `max_memory_gb=4`, `ttl_seconds=30`, `port=8081`, `cache_dir=Path.home() / ".cache" / "huggingface"`. `--mode` other than `embeddings`, or a missing `--model`, raises `SystemExit` with code 2.

- [ ] **Step 1: Write the failing test**

```python
def test_spec_command_parses():
    cfg = parse_args([
        "--mode", "embeddings",
        "--model", "mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ",
        "--max-memory-gb", "4",
        "--ttl", "30",
        "--port", "8081",
    ])
    assert cfg.mode == "embeddings"
    assert cfg.model == "mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ"
    assert cfg.max_memory_gb == 4
    assert cfg.ttl_seconds == 30
    assert cfg.port == 8081

def test_defaults_and_required_model(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cfg = parse_args(["--mode", "embeddings", "--model", "org/name"])
    assert cfg.port == 8081
    assert cfg.ttl_seconds == 30
    assert cfg.max_memory_gb == 4
    assert cfg.cache_dir == tmp_path / ".cache" / "huggingface"

def test_chat_mode_and_missing_model_exit_2():
    with pytest.raises(SystemExit) as chat:
        parse_args(["--mode", "chat", "--model", "org/name"])
    assert chat.value.code == 2
    with pytest.raises(SystemExit) as missing:
        parse_args(["--mode", "embeddings"])
    assert missing.value.code == 2
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_cli.py -v`
Expected: FAIL, `parse_args` is not defined.

- [ ] **Step 3: Implement `parse_args` in `src/mlx_router/cli.py`**

Use argparse. Add `pyproject.toml` with `requires-python = ">=3.11"`, dependencies `mlx`, `mlx-embeddings`, `huggingface_hub`, `starlette`, `uvicorn`, and a script entry `mlx-router = mlx_router.main:main`. `main` can be a stub that raises `SystemExit(0)` until Task 7. Package layout is `src/mlx_router`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_cli.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add pyproject.toml src/mlx_router/cli.py src/mlx_router/main.py tests/test_cli.py
git commit -m "feat: parse embeddings server CLI"
```

### Task 2: Single instance lock

**Files:**
- Create: `src/mlx_router/lock.py`
- Create: `tests/test_lock.py`

**Interfaces:**
- Consumes: nothing
- Produces: `InstanceAlreadyRunning(RuntimeError)` and `acquire_instance_lock(lock_path: Path) -> TextIO`. Non-blocking exclusive `fcntl.flock`. The returned handle must stay open. The second acquire on the same path raises `InstanceAlreadyRunning` and does not replace the first holder. Create parent directories.

- [ ] **Step 1: Write the failing test**

```python
def test_second_acquire_fails_while_first_is_held(tmp_path):
    path = tmp_path / "state" / "instance.lock"
    first = acquire_instance_lock(path)
    try:
        with pytest.raises(InstanceAlreadyRunning):
            acquire_instance_lock(path)
    finally:
        first.close()

def test_lock_is_free_after_holder_closes(tmp_path):
    path = tmp_path / "instance.lock"
    acquire_instance_lock(path).close()
    second = acquire_instance_lock(path)
    second.close()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_lock.py -v`
Expected: FAIL, `acquire_instance_lock` is not defined.

- [ ] **Step 3: Implement `acquire_instance_lock` in `src/mlx_router/lock.py`**

Open the file append-binary, `flock(LOCK_EX | LOCK_NB)`, translate `BlockingIOError` into `InstanceAlreadyRunning`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_lock.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mlx_router/lock.py tests/test_lock.py
git commit -m "feat: refuse a second mlx-router process"
```

### Task 3: Weight budget and MLX limits

**Files:**
- Create: `src/mlx_router/budget.py`
- Create: `tests/test_budget.py`

**Interfaces:**
- Consumes: nothing
- Produces: `WeightsTooLarge(RuntimeError)` with attributes `nbytes: int` and `limit_bytes: int`. `safetensors_nbytes(snapshot_dir: Path) -> int` sums every `*.safetensors` under the directory. `assert_weights_fit(snapshot_dir: Path, max_memory_gb: float) -> None` raises `WeightsTooLarge` when the sum is greater than `int(max_memory_gb * 1024**3)`. `apply_memory_limits(max_memory_gb: float, mx_module: object) -> None` calls `set_memory_limit(int(max_memory_gb * 1024**3))` and `set_cache_limit(256 * 1024 * 1024)` on that module. `CACHE_LIMIT_BYTES = 256 * 1024 * 1024`.

- [ ] **Step 1: Write the failing test**

```python
def test_weights_over_budget_raise(tmp_path):
    blob = tmp_path / "model.safetensors"
    blob.write_bytes(b"x" * 100)
    with pytest.raises(WeightsTooLarge) as raised:
        assert_weights_fit(tmp_path, max_memory_gb=100 / 1024**3 - 0.0000001)
    assert raised.value.nbytes == 100

def test_weights_under_budget_pass(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"x" * 100)
    assert_weights_fit(tmp_path, max_memory_gb=4)

def test_apply_memory_limits_uses_budget():
    calls = {}
    class Mx:
        def set_memory_limit(self, n):
            calls["memory"] = n
        def set_cache_limit(self, n):
            calls["cache"] = n
    apply_memory_limits(4, Mx())
    assert calls["memory"] == 4 * 1024**3
    assert calls["cache"] == 256 * 1024 * 1024

def test_oversized_weights_do_not_load(tmp_path, monkeypatch):
    (tmp_path / "model.safetensors").write_bytes(b"x" * 32)
    loaded = []
    monkeypatch.setitem(__import__("sys").modules, "mlx_embeddings",
                         type("M", (), {"load": lambda path: loaded.append(path)})())
    with pytest.raises(WeightsTooLarge):
        assert_weights_fit(tmp_path, max_memory_gb=16 / 1024**3)
    assert loaded == []
```

The last test's budget is 16 bytes, below the 32-byte file. `assert_weights_fit` must not import or call `mlx_embeddings`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_budget.py -v`
Expected: FAIL, `assert_weights_fit` is not defined.

- [ ] **Step 3: Implement the three functions in `src/mlx_router/budget.py`**

Sum file sizes with `Path.rglob("*.safetensors")`. Compare with integer bytes. `apply_memory_limits` only calls the two setters.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_budget.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mlx_router/budget.py tests/test_budget.py
git commit -m "feat: reject weights that exceed the memory budget"
```

### Task 4: Hugging Face snapshot cache

**Files:**
- Create: `src/mlx_router/cache.py`
- Create: `tests/test_cache.py`

**Interfaces:**
- Consumes: nothing
- Produces: `resolve_snapshot(model: str, cache_dir: Path, download) -> Path`. `download` is called once as `download(repo_id=model, cache_dir=str(cache_dir))` and its return value is returned as a `Path`. `resolve_snapshot` does not set environment variables and does not call MLX.

- [ ] **Step 1: Write the failing test**

```python
def test_resolve_snapshot_uses_cache_dir(tmp_path):
    seen = {}
    def download(repo_id, cache_dir):
        seen["repo_id"] = repo_id
        seen["cache_dir"] = cache_dir
        return tmp_path / "snapshots" / "abc"
    path = resolve_snapshot("mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ", tmp_path, download)
    assert seen == {
        "repo_id": "mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ",
        "cache_dir": str(tmp_path),
    }
    assert path == tmp_path / "snapshots" / "abc"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_cache.py -v`
Expected: FAIL, `resolve_snapshot` is not defined.

- [ ] **Step 3: Implement `resolve_snapshot` in `src/mlx_router/cache.py`**

Pass `repo_id` and `cache_dir` through. The process entry point later passes `huggingface_hub.snapshot_download`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_cache.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mlx_router/cache.py tests/test_cache.py
git commit -m "feat: resolve model snapshots from the HF cache"
```

### Task 5: In-memory batch queue

**Files:**
- Create: `src/mlx_router/queue.py`
- Create: `tests/test_queue.py`

**Interfaces:**
- Consumes: nothing
- Produces:
  - `estimate_tokens(text: str) -> int` as `max(1, (len(text) + 3) // 4)`
  - `Busy`, `InputTooLong`, `EmptyInput`, `RequestExpired`, `ShuttingDown` as `Exception` subclasses
  - `Job` with fields `texts: tuple[str, ...]`, `accepted_at: float`, `future: concurrent.futures.Future`
  - `BatchQueue(ttl_seconds: float, max_requests: int = 64, max_tokens: int = 8192, max_input_tokens: int = 2048, batch_max_tokens: int = 2048, batch_max_items: int = 16)`
  - `try_submit(self, texts: list[str], now: float) -> Job`. Rejects an empty list or any empty string with `EmptyInput`. Rejects with `InputTooLong` when any text has `estimate_tokens` greater than `max_input_tokens`, or when the job's own token sum is greater than `batch_max_tokens`. One HTTP request is never split, and it is never a forward above the batch cap. Rejects when the waiting count is already `max_requests`, or the waiting token sum plus this job would exceed `max_tokens`, with `Busy`, and does not store the job. On `ShuttingDown` state, raises `ShuttingDown` and does not store the job.
  - `pop_batch(self, now: float) -> list[Job]`. Jobs with `now - accepted_at >= ttl_seconds` get `RequestExpired` on their future and are not returned. Then take jobs in order until the next job would exceed `batch_max_items` or `batch_max_tokens`. A single waiting job that fits the input cap is returned even when it is the only one. Return `[]` when nothing is waiting.
  - `close(self) -> None`. Further `try_submit` raises `ShuttingDown`. Jobs still waiting get `ShuttingDown` on their future. Jobs already returned by `pop_batch` are left pending.

- [ ] **Step 1: Write the failing test**

Cover at least:

```python
def test_busy_does_not_keep_the_request():
    q = BatchQueue(ttl_seconds=30, max_requests=1, max_tokens=8192)
    q.try_submit(["hello"], now=0)
    with pytest.raises(Busy):
        q.try_submit(["second"], now=0)
    assert len(q.pop_batch(now=0)) == 1
    assert q.pop_batch(now=0) == []

def test_ttl_drops_queued_request_only():
    q = BatchQueue(ttl_seconds=30)
    stale = q.try_submit(["stale"], now=0)
    fresh = q.try_submit(["fresh"], now=10)
    batch = q.pop_batch(now=30)
    assert [job.texts for job in batch] == [("fresh",)]
    assert isinstance(stale.future.exception(), RequestExpired)
    assert not fresh.future.done()

def test_inflight_job_is_not_expired_by_later_pop():
    q = BatchQueue(ttl_seconds=30)
    job = q.try_submit(["x" * 40], now=0)
    inflight = q.pop_batch(now=0)
    assert inflight == [job]
    assert q.pop_batch(now=120) == []
    assert not job.future.done()

def test_close_fails_waiting_jobs_only():
    q = BatchQueue(ttl_seconds=30)
    inflight = q.try_submit(["fly"], now=0)
    taken = q.pop_batch(now=0)
    waiting = q.try_submit(["wait"], now=0)
    q.close()
    assert taken == [inflight]
    assert not inflight.future.done()
    assert isinstance(waiting.future.exception(), ShuttingDown)
    with pytest.raises(ShuttingDown):
        q.try_submit(["more"], now=1)

def test_input_too_long_and_empty():
    q = BatchQueue(ttl_seconds=30, max_input_tokens=2, batch_max_tokens=4)
    with pytest.raises(InputTooLong):
        q.try_submit(["abcdefghij"], now=0)  # estimate_tokens == 3 > max_input_tokens
    with pytest.raises(InputTooLong):
        q.try_submit(["ab", "cd", "ef", "gh", "ij"], now=0)  # token sum 5 > batch_max_tokens 4
    accepted = q.try_submit(["ab", "cd", "ef"], now=0)  # token sum 3
    with pytest.raises(EmptyInput):
        q.try_submit([""], now=0)
    assert q.pop_batch(now=0) == [accepted]
```

`estimate_tokens("ab")` is 1. `estimate_tokens("abcdefghij")` is 3. A job is too long when any text exceeds `max_input_tokens` or the job token sum is greater than `batch_max_tokens`.

Also assert a batch stops at `batch_max_items` and at `batch_max_tokens` without dropping the leftover jobs.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_queue.py -v`
Expected: FAIL, `BatchQueue` is not defined.

- [ ] **Step 3: Implement `BatchQueue` in `src/mlx_router/queue.py`**

Use one `threading.Lock` and a `collections.deque`. Set futures after releasing the lock. Token totals use `estimate_tokens`.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_queue.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mlx_router/queue.py tests/test_queue.py
git commit -m "feat: batch queued embedding requests in memory"
```

### Task 6: HTTP embeddings API

**Files:**
- Create: `src/mlx_router/errors.py`
- Create: `src/mlx_router/app.py`
- Create: `tests/test_app.py`

**Interfaces:**
- Consumes: `BatchQueue.try_submit`, `Job.future`, `Busy`, `InputTooLong`, `EmptyInput`, `RequestExpired`, `ShuttingDown` from Task 5. `Config.model` from Task 1.
- Produces: `openai_error(message: str, type_: str, code: str) -> dict` returning `{"error": {"message", "type", "code"}}`. `create_app(model_id: str, queue: BatchQueue) -> Starlette` with `GET /v1/models` and `POST /v1/embeddings`. Status and code map: `EmptyInput` and a missing or non-string `input` → 400 `invalid_request_error` / `empty_input` or `invalid_input`; `InputTooLong` → 400 `invalid_request_error` / `context_length_exceeded`; unknown model id → 404 `invalid_request_error` / `model_not_found`; `Busy` → 429 `server_error` / `busy` and message `server busy`; `RequestExpired` → 408 `server_error` / `timeout`; `ShuttingDown` → 503 `server_error` / `shutting_down`. A successful future of `list[list[float]]` becomes `{"object": "list", "model": model_id, "data": [{"object": "embedding", "index": i, "embedding": vector}, ...], "usage": {"prompt_tokens": estimated, "total_tokens": estimated}}`. `input` may be a string or a list of strings. A string is one text.

- [ ] **Step 1: Write the failing test**

Use Starlette `TestClient`. The queue in these tests is a real `BatchQueue`. A helper thread calls `pop_batch` and sets each future to `[[0.25, 0.5]] * len(texts)` so no MLX is required.

```python
def test_string_input_is_one_embedding():
    # POST {"model": MODEL, "input": "ab"}
    # body["data"] has length 1 and body["data"][0]["embedding"] == [0.25, 0.5]

def test_token_id_input_is_rejected():
    # POST {"model": MODEL, "input": [1, 2, 3]} → 400
    # the worker's embed list stays empty

def test_wrong_model_id():
    # POST {"model": "other", "input": "ab"} → 404 code model_not_found
    # the worker's embed list stays empty

def test_list_input_preserves_order_and_index():
    # input ["aa", "bbb"] → two data items, index 0 then 1

def test_busy_is_openai_429():
    # fill max_requests, next POST → 429, error.code == "busy", error.message == "server busy"
```

`MODEL` is `mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ`. `GET /v1/models` returns that id, `object` `model`, and the list `object` `list`.

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_app.py -v`
Expected: FAIL, `create_app` is not defined.

- [ ] **Step 3: Implement `create_app` in `src/mlx_router/app.py`**

Parse JSON. Check the model id before `try_submit`. Wait on `job.future` and map exceptions to the status codes above. Do not import MLX.

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_app.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mlx_router/errors.py src/mlx_router/app.py tests/test_app.py
git commit -m "feat: serve OpenAI embeddings from the batch queue"
```

### Task 7: Worker, loader, and process lifecycle

**Files:**
- Create: `src/mlx_router/engine.py`
- Create: `src/mlx_router/worker.py`
- Modify: `src/mlx_router/main.py`
- Create: `tests/test_engine.py`
- Create: `tests/test_worker.py`
- Create: `tests/test_main.py`

**Interfaces:**
- Consumes: `Config`, `acquire_instance_lock`, `assert_weights_fit`, `apply_memory_limits`, `resolve_snapshot`, `BatchQueue`, `create_app`.
- Produces:
  - `Embedder` with `embed(self, texts: list[str]) -> list[list[float]]` and `close(self) -> None`.
  - `load_embedder(snapshot_dir: Path, mlx_embeddings_module: object, mx_module: object) -> Embedder`. `embed` calls `mlx_embeddings_module.generate(model, tokenizer, texts)` and returns `outputs.text_embeds` converted with `.tolist()`. One result row per input text. `close` drops the model and tokenizer, calls `mx_module.clear_cache()`, and `gc.collect()`.
  - `run_worker(queue: BatchQueue, embedder: Embedder, stop: threading.Event, window_seconds: float = 0.02) -> None`. Until `stop` is set and a final `pop_batch` returns empty: sleep up to `window_seconds` when the batch is empty; otherwise call `embedder.embed` once with the texts of the batch in order and split the rows back onto each job future. On exception, set that exception on every job in the batch.
  - `serve(config: Config, argv_deps: Deps) -> int` used by `main`. Order: acquire the lock at `Path.home() / ".local" / "state" / "mlx-router" / "instance.lock"`; on `InstanceAlreadyRunning` print `mlx-router already running` to stderr and return 1; `resolve_snapshot`; `assert_weights_fit`; on `WeightsTooLarge` print `weights exceed memory budget` to stderr and return 3; `apply_memory_limits`; `load_embedder`; start `run_worker`; serve uvicorn on `127.0.0.1` and `config.port`; on SIGINT set `stop`, `queue.close()`, join the worker until the in-flight `embed` returns, `embedder.close()`, return 0. `Deps` carries `download`, `mlx_embeddings_module`, `mx_module`, and `serve_http(app, host, port)` so tests inject fakes.

- [ ] **Step 1: Write the failing tests**

```python
def test_load_embedder_returns_rows_and_close_clears_cache():
    # generate returns an object whose text_embeds.tolist() is [[1.0, 0.0], [0.0, 1.0]]
    # close calls mx.clear_cache exactly once

def test_worker_embeds_one_batch_then_stops():
    # two submitted jobs are passed to embed() as one concatenated list
    # each future receives its own row slice
    # embed is called once

def test_second_process_returns_1_without_download(tmp_path, monkeypatch):
    # hold acquire_instance_lock on the same path serve() uses
    # monkeypatch Path.home to tmp_path
    # download raises AssertionError if called
    # serve(config) == 1

def test_oversized_snapshot_returns_3_without_mlx_load(tmp_path, monkeypatch):
    # download returns a directory with a safetensors file larger than the budget
    # mlx load raises AssertionError if called
    # serve(config with a tiny max_memory_gb) == 3

def test_sigint_finishes_inflight_and_fails_the_waiter():
    # embed blocks on an event
    # a second job is submitted after the first pop and before embed returns
    # invoking the installed SIGINT handler unblocks embed
    # the in-flight future has its vector
    # the waiting future has ShuttingDown
    # mx.clear_cache was called
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_engine.py tests/test_worker.py tests/test_main.py -v`
Expected: FAIL, the functions are not defined.

- [ ] **Step 3: Implement engine, worker, and `serve`**

Keep MLX calls inside `load_embedder` only. `run_worker` treats an empty `pop_batch` as "wait for `window_seconds` or `stop`". After `stop` is set, run one more `pop_batch` only for jobs already taken; `queue.close()` has already failed the ones still inside the queue. Install SIGINT in `serve`, not at import.

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_engine.py tests/test_worker.py tests/test_main.py tests/test_cli.py tests/test_lock.py tests/test_budget.py tests/test_cache.py tests/test_queue.py tests/test_app.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mlx_router/engine.py src/mlx_router/worker.py src/mlx_router/main.py tests/test_engine.py tests/test_worker.py tests/test_main.py
git commit -m "feat: load one MLX embedder and unload it on Ctrl-C"
```

### Task 8: Smoke the experimental model

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: the `mlx-router` console script from Task 7.
- Produces: a README with the spec command, the busy and TTL behavior in one sentence each, and the SocratiCode env: `EMBEDDING_PROVIDER=lmstudio`, `EMBEDDING_MODEL=mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ`, `EMBEDDING_DIMENSIONS=1024`, `LMSTUDIO_URL=http://127.0.0.1:8081/v1`.

- [ ] **Step 1: Write the smoke check as a pytest marked optional**

```python
@pytest.mark.smoke
def test_live_embedding_width():
    # skip unless MLX_ROUTER_SMOKE=1
    # POST http://127.0.0.1:8081/v1/embeddings
    # model mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ
    # input "hello"
    # assert len(data[0]["embedding"]) == 1024
```

The test does not start the server. The operator starts it.

- [ ] **Step 2: Run the unit suite without the smoke marker**

Run: `python -m pytest -m "not smoke" -v`
Expected: PASS

- [ ] **Step 3: Document and run the live command**

Start:

```bash
mlx-router --mode embeddings \
  --model mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ \
  --max-memory-gb 4 \
  --ttl 30 \
  --port 8081
```

Then `MLX_ROUTER_SMOKE=1 python -m pytest -m smoke -v`. Expected: one vector of length 1024. Repeat the server start and confirm the log or Hugging Face cache shows no second download. Ctrl-C the server and confirm the process exits. This step needs Apple Silicon, network on the first start, and about 335 MB of weights. If it cannot be run, say so and leave the smoke test skipped.

- [ ] **Step 4: Commit**

```bash
git add README.md tests/test_smoke.py
git commit -m "docs: describe the embeddings experiment"
```
