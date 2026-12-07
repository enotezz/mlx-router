import signal
import threading
import time
from pathlib import Path

import pytest
import uvicorn

from mlx_router.cli import Config
from mlx_router.lock import acquire_instance_lock
from mlx_router.main import Deps, EmbeddingServer, http_config, serve
from mlx_router.queue import ShuttingDown


def _config(tmp_path: Path, max_memory_gb: float = 4.0) -> Config:
    return Config(
        model="org/model",
        max_memory_gb=max_memory_gb,
        ttl_seconds=30.0,
        port=8081,
        cache_dir=tmp_path / "cache",
    )


def _home(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))


def test_http_config_caps_concurrency():
    config = http_config(object(), "127.0.0.1", 8081)
    assert config.host == "127.0.0.1"
    assert config.port == 8081
    assert config.limit_concurrency == 8


def test_second_process_returns_1_without_download(tmp_path, monkeypatch, capsys):
    _home(monkeypatch, tmp_path)
    lock_path = tmp_path / ".local" / "state" / "mlx-router" / "instance.lock"
    held = acquire_instance_lock(lock_path)

    def download(**_kwargs):
        raise AssertionError("download")

    def serve_http(_app, _host, _port):
        raise AssertionError("serve")

    class _Boom:
        def load(self, *_args, **_kwargs):
            raise AssertionError("mlx load")

    deps = Deps(download, _Boom(), _Boom(), serve_http)
    try:
        assert serve(_config(tmp_path), deps) == 1
    finally:
        held.close()
    assert capsys.readouterr().err.strip() == "mlx-router already running"


def test_oversized_snapshot_returns_3_without_mlx_load(tmp_path, monkeypatch, capsys):
    _home(monkeypatch, tmp_path)
    captured: dict = {}

    def download(*, repo_id: str, cache_dir: str) -> str:
        captured["cache_dir"] = cache_dir
        snapshot = Path(cache_dir) / repo_id
        snapshot.mkdir(parents=True)
        (snapshot / "model.safetensors").write_bytes(b"x" * 4096)
        return str(snapshot)

    def serve_http(_app, _host, _port):
        raise AssertionError("serve")

    class _Mlx:
        def load(self, *_args, **_kwargs):
            raise AssertionError("mlx load")

        def generate(self, *_args, **_kwargs):
            raise AssertionError("generate")

    class _Mx:
        def set_memory_limit(self, _nbytes: int) -> None:
            raise AssertionError("memory limit")

        def set_cache_limit(self, _nbytes: int) -> None:
            raise AssertionError("cache limit")

        def clear_cache(self) -> None:
            raise AssertionError("clear")

    deps = Deps(download, _Mlx(), _Mx(), serve_http)
    config = _config(tmp_path, max_memory_gb=1e-6)
    assert serve(config, deps) == 3
    assert captured["cache_dir"] == str(config.cache_dir)
    assert capsys.readouterr().err.strip() == "weights exceed memory budget"


def test_serve_uses_configured_token_caps(tmp_path, monkeypatch):
    _home(monkeypatch, tmp_path)
    captured: dict = {}

    def download(*, repo_id: str, cache_dir: str) -> str:
        snapshot = Path(cache_dir) / repo_id
        snapshot.mkdir(parents=True)
        (snapshot / "model.safetensors").write_bytes(b"x")
        return str(snapshot)

    def serve_http(app, _host, _port):
        captured["queue"] = app.state.mlx_queue

    class _Mlx:
        def load(self, *_args, **_kwargs):
            return object(), object()

        def generate(self, *_args, **_kwargs):
            raise AssertionError("generate")

    class _Mx:
        def set_memory_limit(self, _nbytes: int) -> None:
            return None

        def set_cache_limit(self, _nbytes: int) -> None:
            return None

        def clear_cache(self) -> None:
            return None

    deps = Deps(download, _Mlx(), _Mx(), serve_http)
    config = Config(
        model="org/model",
        max_memory_gb=4,
        ttl_seconds=30.0,
        port=8081,
        cache_dir=tmp_path / "cache",
        max_input_tokens=100,
        max_queue_tokens=400,
    )
    assert serve(config, deps) == 0
    queue = captured["queue"]
    assert queue.max_tokens == 400
    assert queue.max_input_tokens == 100
    assert queue.batch_max_tokens == 100
    assert queue.batch_max_items == 16


def test_sigint_finishes_inflight_and_fails_the_waiter(tmp_path, monkeypatch):
    _home(monkeypatch, tmp_path)
    started = threading.Event()
    release = threading.Event()
    cleared = {"n": 0}
    limits = {"memory": None, "cache": None}

    def download(*, repo_id: str, cache_dir: str) -> str:
        snapshot = Path(cache_dir) / "snap"
        snapshot.mkdir(parents=True)
        (snapshot / "model.safetensors").write_bytes(b"x")
        return str(snapshot)

    class _Outputs:
        def __init__(self, rows: list[list[float]]) -> None:
            self.text_embeds = type("E", (), {"tolist": lambda self: rows})()

    class _Tok:
        def __call__(self, _text: str, **_kwargs: object) -> dict:
            return {"input_ids": [0]}

    class _Mlx:
        def load(self, snapshot_dir: object) -> tuple[object, object]:
            assert Path(str(snapshot_dir)).is_dir()
            return object(), _Tok()

        def generate(
            self,
            _model,
            _tokenizer,
            texts: list[str],
            max_length: int | None = None,
            truncation: bool = True,
        ) -> _Outputs:
            started.set()
            assert release.wait(timeout=2)
            return _Outputs([[0.5, 0.25] for _text in texts])

    class _Mx:
        def set_memory_limit(self, nbytes: int) -> None:
            limits["memory"] = nbytes

        def set_cache_limit(self, nbytes: int) -> None:
            limits["cache"] = nbytes

        def clear_cache(self) -> None:
            cleared["n"] += 1

    captured: dict = {}

    def serve_http(app, host, port):
        assert host == "127.0.0.1"
        assert port == 8081
        assert app is not None
        queue = captured["queue"]
        first = queue.try_submit(["inflight"], time.monotonic())
        assert started.wait(timeout=2)
        second = queue.try_submit(["waiting"], time.monotonic())
        server = EmbeddingServer(uvicorn.Config(app, host=host, port=port))
        server.handle_exit(signal.SIGINT, None)
        assert server.should_exit is True
        assert server._captured_signals == []
        assert not second.future.done()
        release.set()
        captured["first"] = first
        captured["second"] = second

    deps = Deps(download, _Mlx(), _Mx(), serve_http)

    import mlx_router.main as main_mod

    real_create = main_mod.create_app

    def capture_app(model_id, queue):
        captured["queue"] = queue
        return real_create(model_id, queue)

    monkeypatch.setattr(main_mod, "create_app", capture_app)
    previous = signal.getsignal(signal.SIGINT)
    assert serve(_config(tmp_path), deps) == 0
    assert signal.getsignal(signal.SIGINT) is previous
    assert isinstance(captured["second"].future.exception(timeout=1), ShuttingDown)
    assert captured["first"].future.result(timeout=2) == [[0.5, 0.25]]
    assert cleared["n"] == 1
    assert limits["memory"] == int(4.0 * 1024**3)
    assert limits["cache"] == 256 * 1024 * 1024


def test_failure_after_start_closes_embedder_and_joins(tmp_path, monkeypatch):
    _home(monkeypatch, tmp_path)
    cleared = {"n": 0}
    joined: list[threading.Thread] = []

    def download(*, repo_id: str, cache_dir: str) -> str:
        snapshot = Path(cache_dir) / "snap"
        snapshot.mkdir(parents=True)
        (snapshot / "model.safetensors").write_bytes(b"x")
        return str(snapshot)

    class _Mlx:
        def load(self, _snapshot_dir: object) -> tuple[object, object]:
            return object(), object()

        def generate(self, *_args, **_kwargs):
            raise AssertionError("generate")

    class _Mx:
        def set_memory_limit(self, _nbytes: int) -> None:
            return None

        def set_cache_limit(self, _nbytes: int) -> None:
            return None

        def clear_cache(self) -> None:
            cleared["n"] += 1

    def serve_http(_app, _host, _port):
        raise RuntimeError("serve failed")

    import mlx_router.main as main_mod

    class _TrackingThread(threading.Thread):
        def join(self, timeout=None):
            joined.append(self)
            return super().join(timeout)

    monkeypatch.setattr(main_mod.threading, "Thread", _TrackingThread)
    deps = Deps(download, _Mlx(), _Mx(), serve_http)
    with pytest.raises(RuntimeError, match="serve failed"):
        serve(_config(tmp_path), deps)
    assert cleared["n"] == 1
    assert len(joined) == 1
    assert not joined[0].is_alive()


def _snapshot_download():
    def download(*, repo_id: str, cache_dir: str) -> str:
        snapshot = Path(cache_dir) / "snap"
        snapshot.mkdir(parents=True)
        (snapshot / "model.safetensors").write_bytes(b"x")
        return str(snapshot)

    return download


class _Tok:
    def __call__(self, _text: str, **_kwargs: object) -> dict:
        return {"input_ids": [0]}


def test_handle_exit_does_not_close_the_queue(tmp_path, monkeypatch):
    _home(monkeypatch, tmp_path)
    started = threading.Event()
    close_calls: list[str] = []
    captured: dict = {}

    class _Outputs:
        def __init__(self, rows: list[list[float]]) -> None:
            self.text_embeds = type("E", (), {"tolist": lambda self: rows})()

    class _Mlx:
        def load(self, _snapshot_dir: object) -> tuple[object, object]:
            return object(), _Tok()

        def generate(self, *_args, **_kwargs) -> _Outputs:
            started.set()
            assert captured["stop"].wait(timeout=2)
            return _Outputs([[0.5]])

    class _Mx:
        def set_memory_limit(self, _nbytes: int) -> None:
            return None

        def set_cache_limit(self, _nbytes: int) -> None:
            return None

        def clear_cache(self) -> None:
            return None

    def serve_http(app, host, port):
        captured["stop"] = app.state.mlx_stop
        queue = captured["queue"]
        original_close = queue.close

        def wrapped_close() -> None:
            close_calls.append("close")
            original_close()

        queue.close = wrapped_close
        job = queue.try_submit(["one"], time.monotonic())
        assert started.wait(timeout=2)
        server = EmbeddingServer(uvicorn.Config(app, host=host, port=port))
        server.handle_exit(signal.SIGINT, None)
        assert server.should_exit is True
        assert server._captured_signals == []
        assert close_calls == []
        assert not job.future.done()

    import mlx_router.main as main_mod

    real_create = main_mod.create_app

    def capture_app(model_id, queue):
        captured["queue"] = queue
        return real_create(model_id, queue)

    monkeypatch.setattr(main_mod, "create_app", capture_app)
    deps = Deps(_snapshot_download(), _Mlx(), _Mx(), serve_http)
    assert serve(_config(tmp_path), deps) == 0


def test_keyboard_interrupt_returns_0_after_unload(tmp_path, monkeypatch):
    _home(monkeypatch, tmp_path)
    cleared = {"n": 0}

    class _Mlx:
        def load(self, _snapshot_dir: object) -> tuple[object, object]:
            return object(), object()

        def generate(self, *_args, **_kwargs):
            raise AssertionError("generate")

    class _Mx:
        def set_memory_limit(self, _nbytes: int) -> None:
            return None

        def set_cache_limit(self, _nbytes: int) -> None:
            return None

        def clear_cache(self) -> None:
            cleared["n"] += 1

    def serve_http(_app, _host, _port):
        raise KeyboardInterrupt

    deps = Deps(_snapshot_download(), _Mlx(), _Mx(), serve_http)
    assert serve(_config(tmp_path), deps) == 0
    assert cleared["n"] == 1
    lock_path = tmp_path / ".local" / "state" / "mlx-router" / "instance.lock"
    again = acquire_instance_lock(lock_path)
    again.close()


def test_force_exit_does_not_unload_a_live_worker(tmp_path, monkeypatch):
    _home(monkeypatch, tmp_path)
    cleared = {"n": 0}
    in_embed = threading.Event()
    release = threading.Event()
    captured: dict = {}
    codes: list[int] = []

    class _Outputs:
        def __init__(self, rows: list[list[float]]) -> None:
            self.text_embeds = type("E", (), {"tolist": lambda self: rows})()

    class _Mlx:
        def load(self, _snapshot_dir: object) -> tuple[object, object]:
            return object(), _Tok()

        def generate(self, *_args, **_kwargs) -> _Outputs:
            in_embed.set()
            release.wait()
            return _Outputs([[0.5]])

    class _Mx:
        def set_memory_limit(self, _nbytes: int) -> None:
            return None

        def set_cache_limit(self, _nbytes: int) -> None:
            return None

        def clear_cache(self) -> None:
            cleared["n"] += 1

    def serve_http(app, host, port):
        captured["queue"].try_submit(["blocked"], time.monotonic())
        assert in_embed.wait(timeout=2)
        server = EmbeddingServer(uvicorn.Config(app, host=host, port=port))
        server.handle_exit(signal.SIGINT, None)
        server.handle_exit(signal.SIGINT, None)

    def fake_exit(code: int) -> None:
        codes.append(code)
        raise SystemExit(code)

    import mlx_router.main as main_mod

    real_create = main_mod.create_app

    def capture_app(model_id, queue):
        captured["queue"] = queue
        return real_create(model_id, queue)

    monkeypatch.setattr(main_mod, "create_app", capture_app)
    monkeypatch.setattr(main_mod.os, "_exit", fake_exit)
    deps = Deps(_snapshot_download(), _Mlx(), _Mx(), serve_http)
    try:
        with pytest.raises(SystemExit):
            serve(_config(tmp_path), deps)
        assert codes == [5]
        assert cleared["n"] == 0
    finally:
        release.set()


def _assert_load_failure(tmp_path: Path, monkeypatch, capsys, deps: Deps) -> None:
    _home(monkeypatch, tmp_path)
    assert serve(_config(tmp_path), deps) == 4
    captured = capsys.readouterr()
    assert captured.err == "mlx-router failed to load model\n"
    assert "Traceback" not in captured.err
    assert "Traceback" not in captured.out
    lock_path = tmp_path / ".local" / "state" / "mlx-router" / "instance.lock"
    again = acquire_instance_lock(lock_path)
    again.close()


def test_download_failure_returns_4(tmp_path, monkeypatch, capsys):
    cleared = {"n": 0}

    def download(**_kwargs):
        raise RuntimeError("network down")

    def serve_http(_app, _host, _port):
        raise AssertionError("serve")

    class _Mx:
        def clear_cache(self) -> None:
            cleared["n"] += 1

    deps = Deps(download, object(), _Mx(), serve_http)
    _assert_load_failure(tmp_path, monkeypatch, capsys, deps)
    assert cleared["n"] == 1


def test_load_failure_returns_4(tmp_path, monkeypatch, capsys):
    cleared = {"n": 0}

    class _Mlx:
        def load(self, *_args, **_kwargs):
            raise RuntimeError("load failed")

    class _Mx:
        def set_memory_limit(self, _nbytes: int) -> None:
            return None

        def set_cache_limit(self, _nbytes: int) -> None:
            return None

        def clear_cache(self) -> None:
            cleared["n"] += 1

    def serve_http(_app, _host, _port):
        raise AssertionError("serve")

    deps = Deps(_snapshot_download(), _Mlx(), _Mx(), serve_http)
    _assert_load_failure(tmp_path, monkeypatch, capsys, deps)
    assert cleared["n"] == 1
