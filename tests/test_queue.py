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
)


def _item(text: str) -> PreparedInput:
    if text == "":
        return PreparedInput(ids=())
    return PreparedInput(ids=(1,))


def test_queue_weight_is_id_length():
    queue = BatchQueue(ttl_seconds=30)
    job = queue.try_submit(PreparedInput(ids=(1, 2, 3, 4)), now=0)
    assert job.ids == (1, 2, 3, 4)
    assert job.deadline == 30
    assert queue._waiting_tokens == 4


def test_later_row_keeps_the_request_deadline():
    queue = BatchQueue(ttl_seconds=10)
    now = time.monotonic()
    first = queue.try_submit(PreparedInput(ids=(1,)), now=now)
    second = queue.submit_waiting(
        PreparedInput(ids=(1, 1)),
        deadline=first.deadline,
    )
    assert second.deadline == first.deadline == now + 10
    assert queue.pop_batch(now=now + 9) == [first, second]

    expired = BatchQueue(ttl_seconds=10)
    early = expired.try_submit(PreparedInput(ids=(1,)), now=now)
    late = expired.submit_waiting(PreparedInput(ids=(1,)), deadline=early.deadline)
    assert expired.pop_batch(now=now + 10) == []
    assert isinstance(early.future.exception(timeout=0), RequestExpired)
    assert isinstance(late.future.exception(timeout=0), RequestExpired)


def test_note_abort_drops_every_waiting_row_of_the_request():
    queue = BatchQueue(ttl_seconds=30, max_tokens=100)
    abort = threading.Event()
    first = queue.try_submit(PreparedInput(ids=(1,)), now=0, abort=abort)
    second = queue.try_submit(PreparedInput(ids=(1, 1)), now=0, abort=abort)
    other = queue.try_submit(PreparedInput(ids=(9,)), now=0)
    queue.note_abort(abort)
    assert isinstance(first.future.exception(timeout=0), RequestExpired)
    assert isinstance(second.future.exception(timeout=0), RequestExpired)
    assert queue.pop_batch(now=0) == [other]


def test_note_abort_leaves_a_popped_row():
    queue = BatchQueue(ttl_seconds=30, batch_max_items=1)
    abort = threading.Event()
    popped = queue.try_submit(PreparedInput(ids=(1,)), now=0, abort=abort)
    waiting = queue.try_submit(PreparedInput(ids=(1,)), now=0, abort=abort)
    assert queue.pop_batch(now=0) == [popped]
    queue.note_abort(abort)
    assert not popped.future.done()
    assert isinstance(waiting.future.exception(timeout=0), RequestExpired)


def test_pop_takes_the_oldest_bucket_only():
    queue = BatchQueue(ttl_seconds=30, max_input_tokens=2048)
    long = queue.try_submit(PreparedInput(ids=(1,) * 1000), now=0)
    short = queue.try_submit(PreparedInput(ids=(1,) * 10), now=0)
    also = queue.try_submit(PreparedInput(ids=(1,) * 12), now=0)
    assert queue.pop_batch(now=0) == [long]
    assert queue.pop_batch(now=0) == [short, also]


def test_same_bucket_rows_from_two_requests_share_a_forward():
    queue = BatchQueue(ttl_seconds=30, max_input_tokens=2048)
    older = queue.try_submit(PreparedInput(ids=(1,) * 40), now=0)
    newer = queue.try_submit(PreparedInput(ids=(8,) * 50), now=1)
    assert queue.pop_batch(now=1) == [older, newer]


def test_new_edges_split_the_old_512_bucket():
    queue = BatchQueue(ttl_seconds=30, max_input_tokens=2048)
    short = queue.try_submit(PreparedInput(ids=(1,) * 290), now=0)
    mid = queue.try_submit(PreparedInput(ids=(1,) * 300), now=0)
    wide = queue.try_submit(PreparedInput(ids=(1,) * 400), now=0)
    assert queue.pop_batch(now=0) == [short, mid]
    assert queue.pop_batch(now=0) == [wide]


def test_edges_past_512_share_a_bucket():
    queue = BatchQueue(ttl_seconds=30, max_input_tokens=2048)
    low = queue.try_submit(PreparedInput(ids=(1,) * 550), now=0)
    mid = queue.try_submit(PreparedInput(ids=(1,) * 570), now=0)
    high = queue.try_submit(PreparedInput(ids=(1,) * 600), now=0)
    assert queue.pop_batch(now=0) == [low, mid]
    assert queue.pop_batch(now=0) == [high]


def test_forward_stops_at_32_rows_and_16384_positions():
    wide = BatchQueue(ttl_seconds=30, bucket=lambda _length: 1024)
    rows = [wide.try_submit(PreparedInput(ids=(1,)), now=0) for _ in range(17)]
    assert wide.pop_batch(now=0) == rows[:16]
    assert wide.pop_batch(now=0) == rows[16:]
    many = BatchQueue(ttl_seconds=30, bucket=lambda _length: 32)
    shorts = [many.try_submit(PreparedInput(ids=(1,)), now=0) for _ in range(33)]
    assert many.pop_batch(now=0) == shorts[:32]
    assert many.pop_batch(now=0) == shorts[32:]


def test_one_row_wider_than_16384_runs_alone():
    queue = BatchQueue(ttl_seconds=30, max_tokens=20000, bucket=lambda _length: 32768)
    first = queue.try_submit(PreparedInput(ids=(1,) * 5000), now=0)
    second = queue.try_submit(PreparedInput(ids=(1,) * 5000), now=0)
    assert queue.pop_batch(now=0) == [first]
    assert queue.pop_batch(now=0) == [second]


def test_busy_does_not_keep_the_request():
    q = BatchQueue(ttl_seconds=30, max_requests=1, max_tokens=8192)
    q.try_submit(_item("hello"), now=0)
    with pytest.raises(Busy):
        q.try_submit(_item("second"), now=0)
    assert len(q.pop_batch(now=0)) == 1
    assert q.pop_batch(now=0) == []


def test_busy_on_token_budget_does_not_keep_the_request():
    q = BatchQueue(ttl_seconds=30, max_requests=64, max_tokens=2, max_input_tokens=8)
    q.try_submit(PreparedInput(ids=(1, 1)), now=0)
    with pytest.raises(Busy):
        q.try_submit(PreparedInput(ids=(1,)), now=0)
    batch = q.pop_batch(now=0)
    assert [job.ids for job in batch] == [(1, 1)]
    assert q.pop_batch(now=0) == []


def test_ttl_drops_queued_request_only():
    q = BatchQueue(ttl_seconds=30)
    now = time.monotonic()
    stale = q.try_submit(_item("stale"), now=now)
    sibling = q.submit_waiting(_item("sibling"), deadline=stale.deadline)
    fresh = q.try_submit(_item("fresh"), now=now + 10)
    batch = q.pop_batch(now=now + 30)
    assert batch == [fresh]
    assert isinstance(stale.future.exception(), RequestExpired)
    assert isinstance(sibling.future.exception(), RequestExpired)
    assert not fresh.future.done()


def test_inflight_job_is_not_expired_by_later_pop():
    q = BatchQueue(ttl_seconds=30)
    job = q.try_submit(_item("x" * 40), now=0)
    inflight = q.pop_batch(now=0)
    assert inflight == [job]
    assert q.pop_batch(now=120) == []
    assert not job.future.done()


def test_close_fails_waiting_jobs_only():
    q = BatchQueue(ttl_seconds=30)
    inflight = q.try_submit(_item("fly"), now=0)
    taken = q.pop_batch(now=0)
    waiting = q.try_submit(_item("wait"), now=0)
    q.close()
    assert taken == [inflight]
    assert not inflight.future.done()
    assert isinstance(waiting.future.exception(), ShuttingDown)
    with pytest.raises(ShuttingDown):
        q.try_submit(_item("more"), now=1)


def test_input_too_long_and_empty():
    q = BatchQueue(ttl_seconds=30, max_input_tokens=2)
    with pytest.raises(InputTooLong):
        q.try_submit(PreparedInput(ids=(1, 1, 1)), now=0)
    accepted = q.try_submit(_item("ab"), now=0)
    with pytest.raises(EmptyInput):
        q.try_submit(_item(""), now=0)
    assert q.pop_batch(now=0) == [accepted]


def test_batch_stops_at_max_items_without_dropping_leftovers():
    q = BatchQueue(ttl_seconds=30, batch_max_items=2)
    first = q.try_submit(_item("a"), now=0)
    second = q.try_submit(_item("b"), now=0)
    third = q.try_submit(_item("c"), now=0)
    assert q.pop_batch(now=0) == [first, second]
    assert q.pop_batch(now=0) == [third]
    assert not third.future.done()


def test_submit_waiting_returns_immediately_when_there_is_room():
    queue = BatchQueue(ttl_seconds=30, max_requests=1)
    job = queue.submit_waiting(_item("ab"), deadline=time.monotonic() + 5)
    assert job.ids == (1,)
    assert queue.pop_batch(time.monotonic()) == [job]


def test_submit_waiting_blocks_until_pop_frees_a_slot():
    queue = BatchQueue(ttl_seconds=30, max_requests=1)
    held = queue.try_submit(_item("held"), now=time.monotonic())
    entered = threading.Event()
    real_wait = queue._space.wait

    def wait(timeout=None):
        entered.set()
        return real_wait(timeout)

    queue._space.wait = wait
    result: dict = {}

    def waiter() -> None:
        try:
            result["job"] = queue.submit_waiting(_item("cd"), deadline=time.monotonic() + 5)
        except Exception as exc:
            result["error"] = exc

    thread = threading.Thread(target=waiter)
    thread.start()
    assert entered.wait(timeout=2)
    assert "job" not in result
    assert queue.pop_batch(time.monotonic()) == [held]
    thread.join(timeout=2)
    assert result["job"].ids == (1,)
    assert [job.ids for job in queue.pop_batch(time.monotonic())] == [(1,)]


def test_submit_waiting_expires_without_enqueueing():
    queue = BatchQueue(ttl_seconds=30, max_requests=1)
    held = queue.try_submit(_item("held"), now=time.monotonic())
    started = time.monotonic()
    with pytest.raises(RequestExpired):
        queue.submit_waiting(_item("cd"), deadline=started + 0.2)
    elapsed = time.monotonic() - started
    assert elapsed < 2
    assert elapsed >= 0.15
    assert queue.pop_batch(time.monotonic()) == [held]


def test_submit_waiting_rejects_a_deadline_that_has_already_passed():
    queue = BatchQueue(ttl_seconds=30, max_requests=2)
    with pytest.raises(RequestExpired):
        queue.submit_waiting(_item("ab"), deadline=time.monotonic() - 1)
    assert queue.pop_batch(time.monotonic()) == []


def test_submit_waiting_shutdown_wakes_the_waiter():
    queue = BatchQueue(ttl_seconds=30, max_requests=1)
    queue.try_submit(_item("held"), now=time.monotonic())
    result: dict = {}
    entered = threading.Event()
    real_wait = queue._space.wait

    def wait(timeout=None):
        entered.set()
        return real_wait(timeout)

    queue._space.wait = wait

    def waiter() -> None:
        try:
            queue.submit_waiting(_item("cd"), deadline=time.monotonic() + 5)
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
    held = queue.try_submit(_item("held"), now=time.monotonic())
    abort = threading.Event()
    result: dict = {}

    def waiter() -> None:
        try:
            queue.submit_waiting(_item("cd"), deadline=time.monotonic() + 5, abort=abort)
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
    queued = queue.submit_waiting(_item("ab"), deadline=time.monotonic() + 5, abort=abort)
    other = queue.try_submit(_item("cd"), now=time.monotonic())
    queue.note_abort(abort)
    assert isinstance(queued.future.exception(timeout=0), RequestExpired)
    assert queue.pop_batch(time.monotonic()) == [other]
    assert queue._waiting_tokens == 0


def test_embed_rows_submits_every_item_before_the_first_await():
    import asyncio

    from mlx_router.app import _embed_rows

    queue = BatchQueue(ttl_seconds=30, max_input_tokens=2048)
    items = [
        PreparedInput(ids=(1,) * 10),
        PreparedInput(ids=(1,) * 100),
        PreparedInput(ids=(1,) * 12),
    ]
    submitted: list[list[tuple[int, ...]]] = []
    real_submit = queue.submit

    def submit(rows, now, abort=None):
        submitted.append([item.ids for item in rows])
        return real_submit(rows, now, abort)

    queue.submit = submit  # type: ignore[method-assign]

    async def run() -> None:
        task = asyncio.create_task(_embed_rows(queue, items))
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline and not submitted:
            await asyncio.sleep(0.01)
        assert submitted == [[item.ids for item in items]]
        queued = [job for job, _tokens in queue._waiting]
        assert [len(job.ids) for job in queued] == [10, 100, 12]
        assert not any(job.future.done() for job in queued)
        assert [len(job.ids) for job in queue.pop_batch(time.monotonic())] == [10, 12]
        assert [len(job.ids) for job in queue.pop_batch(time.monotonic())] == [100]
        for index, job in enumerate(queued):
            job.future.set_result([float(index)])
        assert await asyncio.wait_for(task, timeout=2) == [[0.0], [1.0], [2.0]]

    asyncio.run(run())


def test_embed_rows_aborts_every_waiting_row_on_cancel():
    import asyncio

    from mlx_router.app import _embed_rows

    queue = BatchQueue(ttl_seconds=30, max_requests=1)
    entered = threading.Event()
    real_wait = queue._space.wait

    def wait(timeout=None):
        entered.set()
        return real_wait(timeout)

    queue._space.wait = wait

    async def run() -> None:
        task = asyncio.create_task(
            _embed_rows(
                queue,
                [PreparedInput(ids=(1,)), PreparedInput(ids=(2,))],
            )
        )
        while not queue._waiting:
            await asyncio.sleep(0.01)
        while not entered.is_set():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert queue.pop_batch(time.monotonic()) == []


def test_submit_waiting_rejects_an_abort_that_is_already_set():
    queue = BatchQueue(ttl_seconds=30)
    abort = threading.Event()
    abort.set()
    with pytest.raises(RequestExpired):
        queue.submit_waiting(_item("ab"), deadline=time.monotonic() + 5, abort=abort)
    assert queue.pop_batch(time.monotonic()) == []


def test_submit_waiting_rejects_empty_and_too_long_without_waiting():
    queue = BatchQueue(ttl_seconds=30, max_requests=1, max_input_tokens=2)
    queue.try_submit(_item("held"), now=time.monotonic())
    with pytest.raises(InputTooLong):
        queue.submit_waiting(PreparedInput(ids=(1, 1, 1)), deadline=time.monotonic() + 5)
    with pytest.raises(EmptyInput):
        queue.submit_waiting(_item(""), deadline=time.monotonic() + 5)
    assert [job.ids for job in queue.pop_batch(time.monotonic())] == [(1,)]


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


def test_pop_batch_expires_a_stale_job_behind_a_fresh_head():
    queue = BatchQueue(ttl_seconds=5)
    now = time.monotonic()
    fresh = queue.try_submit(_item("fresh"), now=now + 10)
    stale = queue.try_submit(_item("stale"), now=now)
    sibling = queue.submit_waiting(_item("sibling"), deadline=stale.deadline)
    assert queue.pop_batch(now=now + 5) == [fresh]
    assert isinstance(stale.future.exception(timeout=0), RequestExpired)
    assert isinstance(sibling.future.exception(timeout=0), RequestExpired)


def test_close_ignores_a_cancelled_future():
    queue = BatchQueue(ttl_seconds=30)
    job = queue.try_submit(_item("aa"), now=0)
    job.future.cancel()
    queue.close()
    assert queue.pop_batch(now=0) == []


def test_pop_batch_ignores_a_cancelled_expired_future():
    queue = BatchQueue(ttl_seconds=5)
    job = queue.try_submit(_item("aa"), now=0)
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
    queue.try_submit(_item("ab"), now=0)
    thread.join(timeout=1)
    assert not thread.is_alive()


def test_one_text_between_the_default_batch_and_a_raised_cap_is_queued():
    queue = BatchQueue(
        ttl_seconds=30,
        max_input_tokens=8192,
        max_tokens=8192,
    )
    job = queue.try_submit(PreparedInput(ids=(1,) * 3000), now=0)
    assert job.future.done() is False


def test_texts_under_the_per_text_cap_are_not_a_batch_overflow():
    queue = BatchQueue(
        ttl_seconds=30,
        max_input_tokens=512,
    )
    rows = [queue.try_submit(PreparedInput(ids=(1,) * 200), now=0) for _ in range(3)]
    assert queue.pop_batch(now=0) == rows


def test_close_continues_when_set_exception_raises_invalid_state():
    queue = BatchQueue(ttl_seconds=30)
    first = queue.try_submit(_item("aa"), now=0)
    second = queue.try_submit(_item("bb"), now=0)

    def raise_invalid(_exc: BaseException) -> None:
        raise InvalidStateError()

    first.future.set_exception = raise_invalid  # type: ignore[method-assign]
    queue.close()
    assert isinstance(second.future.exception(timeout=0), ShuttingDown)
