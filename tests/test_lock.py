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
