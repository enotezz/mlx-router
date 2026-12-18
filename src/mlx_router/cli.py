from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from mlx_router.limits import (
    MAX_INPUT_TOKENS,
    MAX_QUEUE_TOKENS,
    MAX_REQUEST_INPUTS,
    MAX_REQUEST_TOKENS,
)


@dataclass(frozen=True)
class Config:
    model: str
    max_memory_gb: float
    ttl_seconds: float
    port: int
    cache_dir: Path
    max_input_tokens: int = MAX_INPUT_TOKENS
    max_queue_tokens: int = MAX_QUEUE_TOKENS
    max_request_inputs: int = MAX_REQUEST_INPUTS
    max_request_tokens: int = MAX_REQUEST_TOKENS
    driver: str | None = None
    query_task: str | None = None
    project: Path | None = None


def parse_args(argv: list[str]) -> Config:
    parser = argparse.ArgumentParser(prog="mlx-router")
    parser.add_argument("--mode", required=True, choices=("embeddings",))
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-memory-gb", type=float, default=16.0)
    parser.add_argument("--ttl", type=float, default=30.0, dest="ttl_seconds")
    parser.add_argument("--port", type=int, default=8081)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--max-input-tokens", type=int, default=MAX_INPUT_TOKENS)
    parser.add_argument("--max-queue-tokens", type=int, default=MAX_QUEUE_TOKENS)
    parser.add_argument("--max-request-inputs", type=int, default=MAX_REQUEST_INPUTS)
    parser.add_argument("--max-request-tokens", type=int, default=MAX_REQUEST_TOKENS)
    parser.add_argument(
        "--driver",
        choices=("socraticode",),
        default=None,
        help="rewrite client input prefixes (requires --query-task)",
    )
    parser.add_argument(
        "--query-task",
        default=None,
        help="task sentence for rewritten queries (requires --driver)",
    )
    parser.add_argument(
        "--project",
        type=Path,
        default=None,
        help="absolute path to an existing project directory to index for analytics",
    )
    args = parser.parse_args(argv)
    if args.project is not None and not (args.project.is_absolute() and args.project.is_dir()):
        parser.error("--project must be an absolute path to an existing directory")
    if (
        args.max_input_tokens < 1
        or args.max_queue_tokens < 1
        or args.max_request_inputs < 1
        or args.max_request_tokens < 1
    ):
        parser.error(
            "--max-input-tokens, --max-queue-tokens, --max-request-inputs, "
            "and --max-request-tokens must be at least 1"
        )
    if args.max_queue_tokens < args.max_input_tokens:
        parser.error("--max-queue-tokens must be at least --max-input-tokens")
    if args.query_task is not None and args.driver is None:
        parser.error("--driver is required with --query-task")
    if args.driver is not None and (args.query_task is None or not args.query_task.strip()):
        parser.error("--query-task is required with --driver")
    del args.mode
    cache_dir = args.cache_dir
    if cache_dir is None:
        cache_dir = Path.home() / ".cache" / "huggingface"
    return Config(
        model=args.model,
        max_memory_gb=args.max_memory_gb,
        ttl_seconds=args.ttl_seconds,
        port=args.port,
        cache_dir=cache_dir,
        max_input_tokens=args.max_input_tokens,
        max_queue_tokens=args.max_queue_tokens,
        max_request_inputs=args.max_request_inputs,
        max_request_tokens=args.max_request_tokens,
        driver=args.driver,
        query_task=args.query_task,
        project=args.project,
    )
