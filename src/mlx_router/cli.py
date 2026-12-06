from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    mode: str
    model: str
    max_memory_gb: float
    ttl_seconds: float
    port: int
    cache_dir: Path


def parse_args(argv: list[str]) -> Config:
    parser = argparse.ArgumentParser(prog="mlx-router")
    parser.add_argument("--mode", required=True, choices=("embeddings",))
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-memory-gb", type=float, default=4.0)
    parser.add_argument("--ttl", type=float, default=30.0, dest="ttl_seconds")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--cache-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    cache_dir = args.cache_dir
    if cache_dir is None:
        cache_dir = Path.home() / ".cache" / "huggingface"
    return Config(
        mode=args.mode,
        model=args.model,
        max_memory_gb=args.max_memory_gb,
        ttl_seconds=args.ttl_seconds,
        port=args.port,
        cache_dir=cache_dir,
    )
