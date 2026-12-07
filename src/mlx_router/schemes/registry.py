from __future__ import annotations

from collections.abc import Iterable
from importlib.metadata import entry_points

from mlx_router.schemes.config import SchemeMissing


def scheme_for(model_type: str, entries: Iterable[tuple[str, type]] | None = None) -> object:
    """Return entries[name]() when name == model_type. None reads the
    mlx_router.embedding_schemes entry-point group. Missing name raises SchemeMissing."""
    if entries is None:
        group = entry_points(group="mlx_router.embedding_schemes")
        entries = [(ep.name, ep.load()) for ep in group]
    for name, constructor in entries:
        if name == model_type:
            return constructor()
    raise SchemeMissing(f"no embedding scheme for model_type {model_type}")
