import threading
import time
from concurrent.futures import InvalidStateError

import pytest

from mlx_router.prepare import PreparedInput
from mlx_router.queue import (
    BatchQueue,
    Busy,
    EmptyInput,
    InputTooLong,
    RequestExpired,
    ShuttingDown,
    estimate_tokens,
)


def _inputs(*texts: str) -> list[PreparedInput]:
    items: list[PreparedInput] = []
    for text in texts:
        if text == "":
            items.append(PreparedInput(ids=(), weight=1))
        else:
            items.append(PreparedInput(ids=(1,), weight=estimate_tokens(text)))
    return items


def test_queue_keeps_the_given_weight():
    q = BatchQueue(ttl_seconds=30)
    item = PreparedInput(ids=(1, 2, 3, 4), weight=1)
    job = q.try_submit([item], now=0)
    assert job.rows == ((1, 2, 3, 4),)
    assert q._waiting_tokens == 1


def test_estimate_tokens():
    assert estimate_tokens("ab") == 1
    assert estimate_tokens("abcdefghij") == 3
    assert estimate_tokens("") == 1


def test_busy_does_not_keep_the_request():
    q = BatchQueue(ttl_seconds=30, max_requests=1, max_tokens=8192)
    q.try_submit(_inputs("hello"), now=0)
    with pytest.raises(Busy):
        q.try_submit(_inputs("second"), now=0)
    assert len(q.pop_batch(now=0)) == 1
    assert q.pop_batch(now=0) == []


def test_busy_on_token_budget_does_not_keep_the_request():
    q = BatchQueue(ttl_seconds=30, max_requests=64, max_tokens=2, max_input_tokens=8)
    q.try_submit(_inputs("abcdefgh"), now=0)  # estimate_tokens == 2
    with pytest.raises(Busy):
        q.try_submit(_inputs("ab"), now=0)
    batch = q.pop_batch(now=0)
    assert [job.rows for job in batch] == [((1,),)]
    assert q.pop_batch(now=0) == []


def test_ttl_drops_queued_request_only():
    q = BatchQueue(ttl_seconds=30)
    stale = q.try_submit(_inputs("stale"), now=0)
    fresh = q.try_submit(_inputs("fresh"), now=10)
    batch = q.pop_batch(now=30)
    assert [job.rows for job in batch] == [((1,),)]
    assert isinstance(stale.future.exception(), RequestExpired)
    assert not fresh.future.done()


def test_inflight_job_is_not_expired_by_later_pop():
    q = BatchQueue(ttl_seconds=30)
    job = q.try_submit(_inputs("x" * 40), now=0)
    inflight = q.pop_batch(now=0)
    assert inflight == [job]
    assert q.pop_batch(now=120) == []
    assert not job.future.done()


def test_close_fails_waiting_jobs_only():
    q = BatchQueue(ttl_seconds=30)
    inflight = q.try_submit(_inputs("fly"), now=0)
    taken = q.pop_batch(now=0)
    waiting = q.try_submit(_inputs("wait"), now=0)
    q.close()
    assert taken == [inflight]
    assert not inflight.future.done()
    assert isinstance(waiting.future.exception(), ShuttingDown)
    with pytest.raises(ShuttingDown):
        q.try_submit(_inputs("more"), now=1)


def test_input_too_long_and_empty():
    q = BatchQueue(ttl_seconds=30, max_input_tokens=2, batch_max_tokens=4)
    with pytest.raises(InputTooLong):
        q.try_submit(_inputs("abcdefghij"), now=0)  # estimate_tokens == 3 > max_input_tokens
    with pytest.raises(InputTooLong):
        # token sum 5 > batch_max_tokens 4
        q.try_submit(_inputs("ab", "cd", "ef", "gh", "ij"), now=0)
    accepted = q.try_submit(_inputs("ab", "cd", "ef"), now=0)  # token sum 3
    with pytest.raises(EmptyInput):
        q.try_submit(_inputs(""), now=0)
    with pytest.raises(EmptyInput):
        q.try_submit(_inputs(), now=0)
    assert q.pop_batch(now=0) == [accepted]


def test_batch_stops_at_max_items_without_dropping_leftovers():
    q = BatchQueue(ttl_seconds=30, batch_max_items=2)
    first = q.try_submit(_inputs("a"), now=0)
    second = q.try_submit(_inputs("b"), now=0)
    third = q.try_submit(_inputs("c"), now=0)
    assert q.pop_batch(now=0) == [first, second]
    assert q.pop_batch(now=0) == [third]
    assert not third.future.done()


def test_batch_stops_at_max_tokens_without_dropping_leftovers():
    q = BatchQueue(
        ttl_seconds=30,
        max_tokens=8192,
        max_input_tokens=8,
        batch_max_tokens=2,
        batch_max_items=16,
    )
    first = q.try_submit(_inputs("ab"), now=0)  # 1 token
    second = q.try_submit(_inputs("cd"), now=0)  # 1 token
    third = q.try_submit(_inputs("efgh"), now=0)  # 2 tokens, does not fit with the first two
    assert q.pop_batch(now=0) == [first, second]
    assert q.pop_batch(now=0) == [third]
    assert not third.future.done()


def test_submit_waiting_returns_immediately_when_there_is_room():
    queue = BatchQueue(ttl_seconds=30, max_requests=1)
    job = queue.submit_waiting(_inputs("ab"), deadline=time.monotonic() + 5)
    assert job.rows == ((1,),)
    assert queue.pop_batch(time.monotonic()) == [job]


def test_submit_waiting_blocks_until_pop_frees_a_slot():
    queue = BatchQueue(ttl_seconds=30, max_requests=1, batch_max_tokens=1)
    held = queue.try_submit(_inputs("held"), now=time.monotonic())
    entered = threading.Event()
    real_wait = queue._space.wait

    def wait(timeout=None):
        entered.set()
        return real_wait(timeout)

    queue._space.wait = wait
    result: dict = {}

    def waiter() -> None:
        try:
            result["job"] = queue.submit_waiting(_inputs("cd"), deadline=time.monotonic() + 5)
        except Exception as exc:
            result["error"] = exc

    thread = threading.Thread(target=waiter)
    thread.start()
    assert entered.wait(timeout=2)
    assert "job" not in result
    assert queue.pop_batch(time.monotonic()) == [held]
    thread.join(timeout=2)
    assert result["job"].rows == ((1,),)
    assert [job.rows for job in queue.pop_batch(time.monotonic())] == [((1,),)]


def test_submit_waiting_expires_without_enqueueing():
    queue = BatchQueue(ttl_seconds=30, max_requests=1)
    held = queue.try_submit(_inputs("held"), now=time.monotonic())
    started = time.monotonic()
    with pytest.raises(RequestExpired):
        queue.submit_waiting(_inputs("cd"), deadline=started + 0.2)
    elapsed = time.monotonic() - started
    assert elapsed < 2
    assert elapsed >= 0.15
    assert queue.pop_batch(time.monotonic()) == [held]


def test_submit_waiting_rejects_a_deadline_that_has_already_passed():
    queue = BatchQueue(ttl_seconds=30, max_requests=2)
    with pytest.raises(RequestExpired):
        queue.submit_waiting(_inputs("ab"), deadline=time.monotonic() - 1)
    assert queue.pop_batch(time.monotonic()) == []


def test_submit_waiting_shutdown_wakes_the_waiter():
    queue = BatchQueue(ttl_seconds=30, max_requests=1)
    queue.try_submit(_inputs("held"), now=time.monotonic())
    result: dict = {}
    entered = threading.Event()
    real_wait = queue._space.wait

    def wait(timeout=None):
        entered.set()
        return real_wait(timeout)

    queue._space.wait = wait

    def waiter() -> None:
        try:
            queue.submit_waiting(_inputs("cd"), deadline=time.monotonic() + 5)
        except Exception as exc:
            result["error"] = exc

    thread = threading.Thread(target=waiter)
    thread.start()
    assert entered.wait(timeout=2)
    queue.close()
    thread.join(timeout=2)
    assert isinstance(result["error"], ShuttingDown)
    assert queue.pop_batch(time.monotonic()) == []


def test_note_abort_removes_a_waiter_before_it_enqueues():
    queue = BatchQueue(ttl_seconds=30, max_requests=1)
    held = queue.try_submit(_inputs("held"), now=time.monotonic())
    abort = threading.Event()
    result: dict = {}

    def waiter() -> None:
        try:
            queue.submit_waiting(_inputs("cd"), deadline=time.monotonic() + 5, abort=abort)
        except Exception as exc:
            result["error"] = exc

    entered = threading.Event()
    real_wait = queue._space.wait

    def wait(timeout=None):
        entered.set()
        return real_wait(timeout)

    queue._space.wait = wait
    thread = threading.Thread(target=waiter)
    thread.start()
    assert entered.wait(timeout=2)
    queue.note_abort(abort)
    thread.join(timeout=2)
    assert isinstance(result["error"], RequestExpired)
    assert queue.pop_batch(time.monotonic()) == [held]


def test_note_abort_completes_a_job_already_in_the_queue():
    queue = BatchQueue(ttl_seconds=30, max_tokens=4)
    abort = threading.Event()
    queued = queue.submit_waiting(_inputs("ab"), deadline=time.monotonic() + 5, abort=abort)
    other = queue.try_submit(_inputs("cd"), now=time.monotonic())
    queue.note_abort(abort)
    assert isinstance(queued.future.exception(timeout=0), RequestExpired)
    assert queue.pop_batch(time.monotonic()) == [other]
    assert queue._waiting_tokens == 0


def test_embed_groups_calls_note_abort_when_the_wait_is_cancelled():
    import asyncio

    from mlx_router.app import _embed_groups

    queue = BatchQueue(ttl_seconds=30, max_requests=1, batch_max_tokens=1)
    entered = threading.Event()
    real_wait = queue._space.wait

    def wait(timeout=None):
        entered.set()
        return real_wait(timeout)

    queue._space.wait = wait

    async def run() -> None:
        task = asyncio.create_task(_embed_groups(queue, [_inputs("ab"), _inputs("cd")]))
        while not queue._waiting:
            await asyncio.sleep(0.01)
        queue._waiting[0][0].future.set_result([[0.25]])
        while not entered.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert [job.rows for job in queue.pop_batch(time.monotonic())] == [((1,),)]


def test_submit_waiting_rejects_an_abort_that_is_already_set():
    queue = BatchQueue(ttl_seconds=30)
    abort = threading.Event()
    abort.set()
    with pytest.raises(RequestExpired):
        queue.submit_waiting(_inputs("ab"), deadline=time.monotonic() + 5, abort=abort)
    assert queue.pop_batch(time.monotonic()) == []


def test_submit_waiting_rejects_empty_and_too_long_without_waiting():
    queue = BatchQueue(ttl_seconds=30, max_requests=1, max_input_tokens=2, batch_max_tokens=4)
    queue.try_submit(_inputs("held"), now=time.monotonic())
    with pytest.raises(InputTooLong):
        queue.submit_waiting(_inputs("abcdefghij"), deadline=time.monotonic() + 5)
    with pytest.raises(EmptyInput):
        queue.submit_waiting(_inputs(""), deadline=time.monotonic() + 5)
    assert [job.rows for job in queue.pop_batch(time.monotonic())] == [((1,),)]


def test_queue_exceptions_are_defined_on_errors():
    from mlx_router import errors
    from mlx_router.queue import (
        Busy,
        EmptyInput,
        InputTooLong,
        RequestExpired,
        ShuttingDown,
    )

    assert Busy is errors.Busy
    assert InputTooLong is errors.InputTooLong
    assert EmptyInput is errors.EmptyInput
    assert RequestExpired is errors.RequestExpired
    assert ShuttingDown is errors.ShuttingDown


def test_split_follows_token_and_item_caps():
    tokens = BatchQueue(ttl_seconds=30, batch_max_tokens=4, batch_max_items=16)
    one = PreparedInput(ids=(1,), weight=1)
    assert tokens.split(_inputs("ab", "cd", "ef", "gh", "ij")) == [
        [one, one, one, one],
        [one],
    ]
    items = BatchQueue(ttl_seconds=30, batch_max_tokens=100, batch_max_items=2)
    assert items.split(_inputs("a", "b", "c")) == [[one, one], [one]]


def test_try_submit_rejects_more_texts_than_batch_max_items():
    queue = BatchQueue(ttl_seconds=30, batch_max_items=2, batch_max_tokens=100)
    with pytest.raises(InputTooLong):
        queue.try_submit(_inputs("a", "b", "c"), now=0)
    assert queue.pop_batch(now=0) == []


def test_pop_batch_counts_texts_not_jobs():
    queue = BatchQueue(ttl_seconds=30, batch_max_items=10, batch_max_tokens=100)
    first = queue.try_submit(_inputs("a") * 8, now=0)
    second = queue.try_submit(_inputs("b") * 8, now=0)
    assert queue.pop_batch(now=0) == [first]
    assert queue.pop_batch(now=0) == [second]


def test_pop_batch_expires_a_stale_job_behind_a_fresh_head():
    queue = BatchQueue(ttl_seconds=5)
    fresh = queue.try_submit(_inputs("fresh"), now=10)
    stale = queue.try_submit(_inputs("stale"), now=0)
    assert queue.pop_batch(now=5) == [fresh]
    assert isinstance(stale.future.exception(timeout=0), RequestExpired)


def test_close_ignores_a_cancelled_future():
    queue = BatchQueue(ttl_seconds=30)
    job = queue.try_submit(_inputs("aa"), now=0)
    job.future.cancel()
    queue.close()
    assert queue.pop_batch(now=0) == []


def test_pop_batch_ignores_a_cancelled_expired_future():
    queue = BatchQueue(ttl_seconds=5)
    job = queue.try_submit(_inputs("aa"), now=0)
    job.future.cancel()
    assert queue.pop_batch(now=5) == []


def test_wait_for_work_returns_when_a_job_is_submitted():
    queue = BatchQueue(ttl_seconds=30)
    stop = threading.Event()
    started = threading.Event()

    def waiter() -> None:
        started.set()
        queue.wait_for_work(stop, timeout=5)

    thread = threading.Thread(target=waiter)
    thread.start()
    assert started.wait(timeout=1)
    queue.try_submit(_inputs("ab"), now=0)
    thread.join(timeout=1)
    assert not thread.is_alive()


def test_one_text_between_the_default_batch_and_a_raised_cap_is_queued():
    text = "a" * (3000 * 4 - 3)
    queue = BatchQueue(
        ttl_seconds=30,
        max_input_tokens=8192,
        max_tokens=8192,
        batch_max_tokens=max(2048, 8192),
    )
    job = queue.try_submit(_inputs(text), now=0)
    assert job.future.done() is False


def test_texts_under_the_per_text_cap_are_not_a_batch_overflow():
    text = "a" * (200 * 4 - 3)
    queue = BatchQueue(
        ttl_seconds=30,
        max_input_tokens=512,
        batch_max_tokens=max(2048, 512),
    )
    job = queue.try_submit(_inputs(text, text, text), now=0)
    assert job.future.done() is False


def test_close_continues_when_set_exception_raises_invalid_state():
    queue = BatchQueue(ttl_seconds=30)
    first = queue.try_submit(_inputs("aa"), now=0)
    second = queue.try_submit(_inputs("bb"), now=0)

    def raise_invalid(_exc: BaseException) -> None:
        raise InvalidStateError()

    first.future.set_exception = raise_invalid  # type: ignore[method-assign]
    queue.close()
    assert isinstance(second.future.exception(timeout=0), ShuttingDown)
