# Queue Wait Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An embeddings request that has already placed its first group waits for a free queue slot until its TTL instead of failing with 429.

**Architecture:** `BatchQueue.submit_waiting` blocks on a condition until the queue can take one more job, the deadline passes, or the queue closes. `pop_batch` and `close` wake waiters. The HTTP handler still calls `try_submit` for the first group. Later groups call `submit_waiting` through `asyncio.to_thread`, so the event loop stays free. The deadline is the first job's `accepted_at` plus `ttl_seconds`.

**Tech Stack:** Python 3.11, Starlette, pytest, threading.Condition.

**Spec:** `docs/superpowers/specs/2026-12-07-mlx-embeddings-design.md`. This plan adds one rule the spec does not spell out: a request that has already been accepted waits for room until its own TTL. The spec remains binding for everything else.

## Global Constraints

- One text longer than the token ceiling returns an error and does not touch the model. `try_submit` still raises `InputTooLong` when one text exceeds `max_input_tokens` or a job's token sum exceeds `batch_max_tokens`.
- The queue has a hard cap on waiting jobs (`max_requests`) and waiting tokens (`max_tokens`). A request that has not placed a group answers busy and does not keep that group's body.
- `--ttl` is seconds a request may wait from acceptance. An expired queued job is removed and errors. A batch the worker is already computing is not cancelled by TTL.
- The queue stays in memory. No database.
- One worker, one forward. Do not raise `batch_max_tokens` or `batch_max_items`.
- Shutdown fails queued jobs with `ShuttingDown` and accepts nothing new.

## Review Focus

- A waiter that checks "full" and then waits must not miss a `pop_batch` that happens between the check and the wait. The check and the wait share the queue lock.
- `close` during the wait raises `ShuttingDown` and does not leave the waiting group queued.
- A deadline that has already passed raises `RequestExpired` even when the queue has room, and queues nothing.
- The first group of a full queue is still an immediate 429. The wait starts only after `try_submit` has accepted a group.
- The wait runs in a worker thread via `asyncio.to_thread`. A second HTTP call can still receive 429 while the first call is waiting.

---

### Task 1: BatchQueue.submit_waiting

**Files:**
- Modify: `src/mlx_router/queue.py`
- Test: `tests/test_queue.py`

**Interfaces:**
- Consumes: `try_submit`, `pop_batch`, `close`, `RequestExpired`, `ShuttingDown`, `Busy`, `InputTooLong`, `EmptyInput`
- Produces: `BatchQueue.submit_waiting(self, texts: list[str], deadline: float) -> Job`
  - `deadline` is an absolute `time.monotonic()` value.
  - Raises `EmptyInput`, `InputTooLong`, `RequestExpired`, or `ShuttingDown`. Does not raise `Busy`.
  - The job's `accepted_at` is `time.monotonic()` at the moment it is appended, not the time the caller started waiting.
  - Validation matches `try_submit` and runs before any wait.

- [ ] **Step 1: Write the failing tests**

Add these tests to `tests/test_queue.py`. Use `time` and `threading`.

```python
def test_submit_waiting_returns_immediately_when_there_is_room():
    queue = BatchQueue(ttl_seconds=30, max_requests=1)
    job = queue.submit_waiting(["ab"], deadline=time.monotonic() + 5)
    assert job.texts == ("ab",)
    assert queue.pop_batch(time.monotonic()) == [job]


def test_submit_waiting_blocks_until_pop_frees_a_slot():
    queue = BatchQueue(ttl_seconds=30, max_requests=1, batch_max_tokens=1)
    held = queue.try_submit(["held"], now=time.monotonic())
    entered = threading.Event()
    real_wait = queue._space.wait

    def wait(timeout=None):
        entered.set()
        return real_wait(timeout)

    queue._space.wait = wait
    result: dict = {}

    def waiter() -> None:
        try:
            result["job"] = queue.submit_waiting(["cd"], deadline=time.monotonic() + 5)
        except Exception as exc:
            result["error"] = exc

    thread = threading.Thread(target=waiter)
    thread.start()
    assert entered.wait(timeout=2)
    time.sleep(0.02)
    assert "job" not in result
    assert queue.pop_batch(time.monotonic()) == [held]
    thread.join(timeout=2)
    assert result["job"].texts == ("cd",)
    assert [job.texts for job in queue.pop_batch(time.monotonic())] == [("cd",)]


def test_submit_waiting_expires_without_enqueueing():
    queue = BatchQueue(ttl_seconds=30, max_requests=1)
    held = queue.try_submit(["held"], now=time.monotonic())
    started = time.monotonic()
    with pytest.raises(RequestExpired):
        queue.submit_waiting(["cd"], deadline=started + 0.2)
    assert time.monotonic() - started >= 0.2
    assert queue.pop_batch(time.monotonic()) == [held]


def test_submit_waiting_rejects_a_deadline_that_has_already_passed():
    queue = BatchQueue(ttl_seconds=30, max_requests=2)
    with pytest.raises(RequestExpired):
        queue.submit_waiting(["ab"], deadline=time.monotonic() - 1)
    assert queue.pop_batch(time.monotonic()) == []


def test_submit_waiting_shutdown_wakes_the_waiter():
    queue = BatchQueue(ttl_seconds=30, max_requests=1)
    queue.try_submit(["held"], now=time.monotonic())
    result: dict = {}

    def waiter() -> None:
        try:
            queue.submit_waiting(["cd"], deadline=time.monotonic() + 5)
        except Exception as exc:
            result["error"] = exc

    thread = threading.Thread(target=waiter)
    thread.start()
    time.sleep(0.05)
    assert thread.is_alive()
    queue.close()
    thread.join(timeout=2)
    assert isinstance(result["error"], ShuttingDown)
    assert queue.pop_batch(time.monotonic()) == []


def test_submit_waiting_rejects_empty_and_too_long_without_waiting():
    queue = BatchQueue(ttl_seconds=30, max_requests=1, max_input_tokens=2, batch_max_tokens=4)
    queue.try_submit(["held"], now=time.monotonic())
    with pytest.raises(InputTooLong):
        queue.submit_waiting(["abcdefghij"], deadline=time.monotonic() + 5)
    with pytest.raises(EmptyInput):
        queue.submit_waiting([""], deadline=time.monotonic() + 5)
    assert [job.texts for job in queue.pop_batch(time.monotonic())] == [("held",)]
```

The condition attribute is `BatchQueue._space`, a `threading.Condition` built on the queue lock. Create it in `BatchQueue.__init__` before these tests can pass.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/pytest tests/test_queue.py::test_submit_waiting_returns_immediately_when_there_is_room tests/test_queue.py::test_submit_waiting_blocks_until_pop_frees_a_slot tests/test_queue.py::test_submit_waiting_expires_without_enqueueing tests/test_queue.py::test_submit_waiting_rejects_a_deadline_that_has_already_passed tests/test_queue.py::test_submit_waiting_shutdown_wakes_the_waiter tests/test_queue.py::test_submit_waiting_rejects_empty_and_too_long_without_waiting -q`

Expected: FAIL because `submit_waiting` does not exist.

- [ ] **Step 3: Implement `submit_waiting`**

In `src/mlx_router/queue.py`:

- Add `self._space = threading.Condition(self._lock)` in `__init__`.
- Add `submit_waiting(self, texts: list[str], deadline: float) -> Job` with the validation and wait loop from the Interfaces block.
- Room uses the same predicate as `try_submit`: not closed, `len(self._waiting) < self.max_requests`, and `self._waiting_tokens + job_tokens <= self.max_tokens`.
- On each wake, re-check close, deadline, then room. `Condition.wait` is called with the remaining time until `deadline`.
- At the end of `pop_batch`'s locked section, `notify_all` when at least one job was removed.
- `close` calls `notify_all` while holding the lock after marking the queue closed.

- [ ] **Step 4: Run the queue tests**

Run: `.venv/bin/pytest tests/test_queue.py -q`

Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add src/mlx_router/queue.py tests/test_queue.py
git commit -m "feat: wait for a free queue slot until a deadline"
```

---

### Task 2: HTTP handler waits after the first group

**Files:**
- Modify: `src/mlx_router/app.py` (the `embeddings` handler)
- Test: `tests/test_app.py`

**Interfaces:**
- Consumes: `BatchQueue.submit_waiting(self, texts: list[str], deadline: float) -> Job` from Task 1. `deadline` is `job.accepted_at + queue.ttl_seconds` of the first accepted group.
- Produces: the embeddings response. Later groups are submitted with `await asyncio.to_thread(queue.submit_waiting, group, deadline)`. `RequestExpired` from that call is HTTP 408 `timeout`. `ShuttingDown` is HTTP 503 `shutting_down`. The first group's `Busy` stays HTTP 429 `busy`.

- [ ] **Step 1: Write the failing tests**

Add these tests to `tests/test_app.py`. Keep `test_split_rejected_when_queue_is_full_leaves_queue_unchanged` as it is: a full queue still returns 429 for a new request.

```python
def test_later_group_waits_for_a_slot_and_returns_every_vector():
    queue = BatchQueue(ttl_seconds=5, max_requests=1, batch_max_tokens=1)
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
            if queue._waiting and queue._waiting[0][0].texts == ("ab",):
                break
            time.sleep(0.005)
        first = queue.pop_batch(time.monotonic())
        queue.try_submit(["blk"], time.monotonic())
        first[0].future.set_result([[0.25, 0.5]])
        assert entered.wait(timeout=2)
        time.sleep(0.02)
        busy = client.post("/v1/embeddings", json={"model": MODEL, "input": "zz"})
        result["busy"] = busy.status_code
        assert queue.pop_batch(time.monotonic())[0].texts == ("blk",)
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if queue._waiting and queue._waiting[0][0].texts == ("cd",):
                break
            time.sleep(0.005)
        second = queue.pop_batch(time.monotonic())
        second[0].future.set_result([[0.25, 0.5]])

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


def test_later_group_expires_with_408_and_is_not_queued():
    queue = BatchQueue(ttl_seconds=0.4, max_requests=1, batch_max_tokens=1)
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
            if queue._waiting and queue._waiting[0][0].texts == ("ab",):
                break
            time.sleep(0.005)
        first = queue.pop_batch(time.monotonic())
        queue.try_submit(["blk"], time.monotonic())
        first[0].future.set_result([[0.25, 0.5]])

    poster = threading.Thread(target=post)
    server = threading.Thread(target=serve)
    poster.start()
    server.start()
    poster.join(timeout=3)
    server.join(timeout=3)
    assert result["response"].status_code == 408
    assert result["response"].json()["error"]["code"] == "timeout"
    assert [job.texts for job in queue.pop_batch(time.monotonic())] == [("blk",)]


def test_later_group_shutdown_is_503():
    queue = BatchQueue(ttl_seconds=5, max_requests=1, batch_max_tokens=1)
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
            if queue._waiting and queue._waiting[0][0].texts == ("ab",):
                break
            time.sleep(0.005)
        first = queue.pop_batch(time.monotonic())
        queue.try_submit(["blk"], time.monotonic())
        first[0].future.set_result([[0.25, 0.5]])
        time.sleep(0.05)
        queue.close()

    poster = threading.Thread(target=post)
    server = threading.Thread(target=serve)
    poster.start()
    server.start()
    poster.join(timeout=3)
    server.join(timeout=3)
    assert result["response"].status_code == 503
    assert result["response"].json()["error"]["code"] == "shutting_down"
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `.venv/bin/pytest tests/test_app.py::test_later_group_waits_for_a_slot_and_returns_every_vector tests/test_app.py::test_later_group_expires_with_408_and_is_not_queued tests/test_app.py::test_later_group_shutdown_is_503 -q`

Expected: FAIL. The second group is submitted with `try_submit` and the full queue returns 429, or the call does not wait.

- [ ] **Step 3: Use `submit_waiting` for every group after the first**

In `embeddings`, keep `try_submit` for the first group only. Remember `started = job.accepted_at`. For each following group, compute `deadline = started + queue.ttl_seconds` and await `asyncio.to_thread(queue.submit_waiting, group, deadline)`. Map `RequestExpired` from that call to the existing 408 body and `ShuttingDown` to the existing 503 body.

- [ ] **Step 4: Run the app tests**

Run: `.venv/bin/pytest tests/test_app.py tests/test_queue.py -q --ignore=tests/test_smoke.py`

Expected: PASS. `tests/test_app.py` is not ignored; the ignore flag is harmless if that path is not in the selection.

- [ ] **Step 5: Commit**

```bash
git add src/mlx_router/app.py tests/test_app.py
git commit -m "feat: hold an accepted embeddings request until its TTL"
```
