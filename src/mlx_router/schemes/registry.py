from __future__ import annotations

from collections.abc import Iterable
from importlib.metadata import entry_points

from mlx_router.schemes.config import SchemeMissing


def scheme_for(model_type: str, entries: Iterable[tuple[str, type]] | None = None) -> object:
    if entries is None:
        group = entry_points(group="mlx_router.embedding_schemes")
        matched = next((ep for ep in group if ep.name == model_type), None)
        if matched is not None:
            return matched.load()()
        if model_type == "qwen3":
            from mlx_router.schemes.qwen3 import Qwen3Scheme

            return Qwen3Scheme()
        raise SchemeMissing(f"no embedding scheme for model_type {model_type}")
    for name, constructor in entries:
        if name == model_type:
            return constructor()
    raise SchemeMissing(f"no embedding scheme for model_type {model_type}")
