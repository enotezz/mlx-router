import pytest

from mlx_router.schemes.config import SchemeMissing
from mlx_router.schemes.registry import scheme_for


class Fake:
    def __init__(self) -> None:
        pass


class Other:
    def __init__(self) -> None:
        raise AssertionError("second constructor should not run")


def test_scheme_for_returns_the_named_constructor():
    scheme = scheme_for("qwen3", [("qwen3", Fake), ("other", Other)])
    assert isinstance(scheme, Fake)


def test_missing_scheme_names_the_model_type():
    with pytest.raises(SchemeMissing) as raised:
        scheme_for("bert", [])
    assert str(raised.value) == "no embedding scheme for model_type bert"


def test_scheme_for_loads_only_the_matching_entry_point(monkeypatch):
    class Loaded:
        pass

    class Matching:
        name = "qwen3"

        def load(self):
            return Loaded

    class Broken:
        name = "other"

        def load(self):
            raise AssertionError("other plugin")

    monkeypatch.setattr(
        "mlx_router.schemes.registry.entry_points",
        lambda group: [Broken(), Matching()],
    )
    scheme = scheme_for("qwen3")
    assert isinstance(scheme, Loaded)

    monkeypatch.setattr(
        "mlx_router.schemes.registry.entry_points",
        lambda group: [Broken()],
    )
    fallback = scheme_for("qwen3")
    assert type(fallback).__name__ == "Qwen3Scheme"


def test_scheme_for_instantiates_the_entry_point_class(monkeypatch):
    class Loaded:
        pass

    class FakeEntryPoint:
        name = "qwen3"

        def load(self):
            return Loaded

    monkeypatch.setattr(
        "mlx_router.schemes.registry.entry_points",
        lambda group: [FakeEntryPoint()],
    )
    scheme = scheme_for("qwen3")
    assert isinstance(scheme, Loaded)
    assert type(scheme) is Loaded


def test_missing_entry_point_group_uses_the_builtin_qwen3(monkeypatch):
    monkeypatch.setattr(
        "mlx_router.schemes.registry.entry_points",
        lambda group: [],
    )
    scheme = scheme_for("qwen3")
    assert type(scheme).__name__ == "Qwen3Scheme"
    assert scheme_for.__doc__ is None


def test_installed_entry_point_wins_over_the_builtin(monkeypatch):
    class Loaded:
        pass

    class Matching:
        name = "qwen3"

        def load(self):
            return Loaded

    monkeypatch.setattr(
        "mlx_router.schemes.registry.entry_points",
        lambda group: [Matching()],
    )
    assert type(scheme_for("qwen3")) is Loaded


def test_unknown_type_with_an_empty_group_is_still_missing(monkeypatch):
    monkeypatch.setattr(
        "mlx_router.schemes.registry.entry_points",
        lambda group: [],
    )
    with pytest.raises(SchemeMissing, match="no embedding scheme for model_type bert"):
        scheme_for("bert")
