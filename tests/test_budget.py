import pytest

from mlx_router.budget import (
    CACHE_LIMIT_BYTES,
    WeightsTooLarge,
    apply_memory_limits,
    assert_weights_fit,
)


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
    assert calls["cache"] == CACHE_LIMIT_BYTES


def test_oversized_weights_do_not_load(tmp_path, monkeypatch):
    (tmp_path / "model.safetensors").write_bytes(b"x" * 32)
    loaded = []
    monkeypatch.setitem(
        __import__("sys").modules,
        "mlx_embeddings",
        type("M", (), {"load": lambda path: loaded.append(path)})(),
    )
    with pytest.raises(WeightsTooLarge):
        assert_weights_fit(tmp_path, max_memory_gb=16 / 1024**3)
    assert loaded == []
