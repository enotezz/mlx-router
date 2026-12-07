import pytest

from mlx_router.lock import InstanceAlreadyRunning, acquire_instance_lock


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


def test_flock_oserror_closes_the_handle(tmp_path, monkeypatch):
    closed = {"n": 0}

    class _Handle:
        def fileno(self) -> int:
            return 7

        def close(self) -> None:
            closed["n"] += 1

    def raise_enolck(_fd: int, _op: int) -> None:
        # Darwin maps errno 37 (EALREADY) to BlockingIOError, so OSError(37, ...)
        # would take the already-running path. Keep a plain OSError with those args.
        err = OSError.__new__(OSError)
        err.errno = 37
        err.strerror = "ENOLCK"
        err.args = (37, "ENOLCK")
        raise err

    monkeypatch.setattr("builtins.open", lambda *args, **kwargs: _Handle())
    monkeypatch.setattr("mlx_router.lock.fcntl.flock", raise_enolck)
    with pytest.raises(OSError):
        acquire_instance_lock(tmp_path / "instance.lock")
    assert closed["n"] == 1
