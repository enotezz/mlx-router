from __future__ import annotations

import os
import posixpath
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import uvicorn

from mlx_router.analytics import MetalSampler, package_dir
from mlx_router.app import create_app
from mlx_router.budget import WeightsTooLarge, apply_memory_limits, assert_weights_fit
from mlx_router.cli import Config, parse_args
from mlx_router.limits import FORCE_JOIN_SECONDS, LIMIT_CONCURRENCY
from mlx_router.lock import InstanceAlreadyRunning, acquire_instance_lock
from mlx_router.queue import BatchQueue
from mlx_router.resources import start_sidecar
from mlx_router.schemes.config import (
    InputCapTooLarge,
    QuantUnsupported,
    SchemeMissing,
    UnsupportedArchitecture,
)
from mlx_router.schemes.load import load_embedder
from mlx_router.socraticode import adapter_for
from mlx_router.worker import run_worker

_LOAD_GATES = (SchemeMissing, InputCapTooLarge, QuantUnsupported, UnsupportedArchitecture)

_LOCK = Path(".local") / "state" / "mlx-router" / "instance.lock"


class EmbeddingServer(uvicorn.Server):
    """Handler uvicorn installs inside serve; a signal set before run is replaced."""

    def handle_exit(self, sig: int, frame: object) -> None:
        super().handle_exit(sig, frame)
        self._captured_signals.clear()
        app = self.config.app
        app.state.mlx_stop.set()
        if self.force_exit:
            app.state.mlx_force.set()


@dataclass(frozen=True)
class Deps:
    download: Callable
    mx_module: object
    serve_http: Callable


def http_config(app: object, host: str, port: int) -> uvicorn.Config:
    return uvicorn.Config(app, host=host, port=port, limit_concurrency=LIMIT_CONCURRENCY)


def default_deps() -> Deps:
    import mlx.core as mx
    from huggingface_hub import snapshot_download

    def serve_http(app: object, host: str, port: int) -> None:
        EmbeddingServer(http_config(app, host, port)).run()

    return Deps(snapshot_download, mx, serve_http)


def _clear_mx(mx_module: object) -> None:
    clear_cache = getattr(mx_module, "clear_cache", None)
    if clear_cache is not None:
        clear_cache()


_METAL_PROBES = ("get_active_memory", "get_cache_memory", "get_peak_memory")


def _metal_sampler(mx_module: object, path: Path, model: str) -> MetalSampler | None:
    metal = getattr(mx_module, "metal", None)
    probes = [getattr(metal, name, None) for name in _METAL_PROBES]
    if any(probe is None for probe in probes):
        return None
    return MetalSampler.start(path, model, lambda: tuple(probe() for probe in probes))


def _project_key(config: Config) -> str | None:
    # Same normalization as package_dir; no symlink resolution.
    if config.project is None:
        return None
    return posixpath.normpath(str(config.project))


def _start_observers(config: Config, mx_module: object) -> MetalSampler | None:
    project = _project_key(config)
    assert project is not None
    try:
        start_sidecar(project, config.model, os.getpid())
    except OSError as exc:
        print(f"resource sampling could not start: {exc}", file=sys.stderr)
    try:
        return _metal_sampler(
            mx_module, package_dir(project, config.model) / "metal.jsonl", config.model
        )
    except OSError as exc:
        print(f"resource sampling could not start: {exc}", file=sys.stderr)
        return None


def serve(config: Config, deps: Deps) -> int:
    lock_path = Path.home() / _LOCK
    try:
        lock = acquire_instance_lock(lock_path)
    except InstanceAlreadyRunning:
        print("mlx-router already running", file=sys.stderr)
        return 1
    try:
        try:
            snapshot = Path(deps.download(repo_id=config.model, cache_dir=str(config.cache_dir)))
            try:
                assert_weights_fit(snapshot, config.max_memory_gb)
            except WeightsTooLarge:
                print("weights exceed memory budget", file=sys.stderr)
                return 3
            apply_memory_limits(config.max_memory_gb, deps.mx_module)
            try:
                embedder = load_embedder(
                    snapshot,
                    max_length=config.max_input_tokens,
                    mx_module=deps.mx_module,
                )
            except _LOAD_GATES as exc:
                _clear_mx(deps.mx_module)
                print(str(exc), file=sys.stderr)
                return 4
            created = int(time.time())
            metal = _start_observers(config, deps.mx_module) if config.project is not None else None
        except Exception as exc:
            _clear_mx(deps.mx_module)
            print(
                f"mlx-router failed to load model: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            return 4
        queue: BatchQueue | None = None
        worker: threading.Thread | None = None
        started = False
        stop = threading.Event()
        force = threading.Event()
        try:
            queue = BatchQueue(
                ttl_seconds=config.ttl_seconds,
                max_tokens=config.max_queue_tokens,
                max_input_tokens=config.max_input_tokens,
            )
            app = create_app(
                config.model,
                queue,
                embedder,
                created,
                max_request_inputs=config.max_request_inputs,
                max_request_tokens=config.max_request_tokens,
                adapt=adapter_for(config.driver, config.query_task),
                analytics=(
                    (_project_key(config), config.model) if config.project is not None else None
                ),
            )
            app.state.mlx_stop = stop
            app.state.mlx_force = force
            app.state.mlx_queue = queue
            worker = threading.Thread(
                target=run_worker,
                args=(queue, embedder, stop),
                name="mlx-router-worker",
                daemon=False,
            )
            worker.start()
            started = True
            try:
                deps.serve_http(app, "127.0.0.1", config.port)
            except KeyboardInterrupt:
                return 0
            return 0
        finally:
            stop.set()
            if queue is not None:
                queue.close()
            if started and worker is not None:
                if force.is_set():
                    worker.join(FORCE_JOIN_SECONDS)
                    if worker.is_alive():
                        lock.close()
                        os._exit(5)
                else:
                    worker.join()
            if metal is not None:
                metal.stop()
            embedder.close()
    finally:
        lock.close()


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else argv
    raise SystemExit(serve(parse_args(args), default_deps()))
