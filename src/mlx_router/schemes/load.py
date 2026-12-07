from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

from mlx_router.schemes.config import read_model_config, reject_if_unservable
from mlx_router.schemes.registry import scheme_for


def load_embedder(
    snapshot: Path,
    *,
    max_length: int,
    mx_module: object,
    entries: Iterable[tuple[str, type]] | None = None,
):
    """Read snapshot/config.json, reject_if_unservable, scheme_for, then scheme.load.
    Gates run before scheme.load."""
    config = read_model_config(Path(snapshot) / "config.json")
    reject_if_unservable(config, max_length)
    scheme = scheme_for(config.model_type, entries)
    return scheme.load(snapshot, config, max_length=max_length, mx_module=mx_module)
