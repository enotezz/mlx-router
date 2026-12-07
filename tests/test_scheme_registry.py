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
