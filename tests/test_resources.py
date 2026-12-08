import io
import json
import plistlib
import signal
import subprocess
import sys
import threading
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path

import mlx_router.main as main_mod
from mlx_router import resources
from mlx_router.analytics import MetalSampler, package_dir
from mlx_router.cli import Config
from mlx_router.main import Deps, serve
from mlx_router.resources import (
    launch_powermetrics,
    powermetrics_argv,
    sample_fields,
    start_sidecar,
    supervise,
)
from mlx_router.resources import (
    main as resources_main,
)

MODEL = "org/model"


def test_sample_fields_keep_this_pid_only():
    sample = {
        "elapsed_ns": 1_000_000_000,
        "timestamp": "2026-12-07 10:00:00",
        "processor": {"cpu_energy": 89, "gpu_energy": 31, "combined_power": 59.4},
        "thermal_pressure": "Nominal",
        "gpu": {"freq_hz": 714.8, "idle_ratio": 0.98},
        "tasks": [
            {"pid": 7, "cputime_ms_per_s": 1, "gpu_ms_per_s": 0},
            {"pid": 42, "cputime_ms_per_s": 800, "gpu_ms_per_s": 12},
        ],
    }
    row = sample_fields(sample, 42)
    assert row == {
        "elapsed_ns": 1_000_000_000,
        "timestamp": "2026-12-07 10:00:00",
        "cpu_energy_mj": 89,
        "gpu_energy_mj": 31,
        "combined_power_mw": 59.4,
        "thermal_pressure": "Nominal",
        "gpu_freq_hz": 714.8,
        "gpu_idle_ratio": 0.98,
        "pid": 42,
        "process_cpu_ms_per_s": 800,
        "process_gpu_ms_per_s": 12,
    }


def test_missing_plist_keys_are_null():
    row = sample_fields({}, 42)
    assert row["cpu_energy_mj"] is None
    assert row["process_cpu_ms_per_s"] is None
    assert row["timestamp"] is None
    assert row["pid"] == 42


def test_sample_fields_accept_the_alternate_time_keys():
    sample = {"tasks": [{"pid": 42, "cputime_sample_ms_per_s": 5, "gputime_ms": 7}]}
    row = sample_fields(sample, 42)
    assert row["process_cpu_ms_per_s"] == 5
    assert row["process_gpu_ms_per_s"] == 7


def test_sample_fields_serializes_a_plist_date():
    # powermetrics plist dates come back as naive datetimes. XML drops microseconds.
    parsed = plistlib.loads(
        plistlib.dumps({"timestamp": datetime(2026, 12, 8, 10, 11, 12, tzinfo=UTC)})
    )
    row = sample_fields(parsed, 42)
    assert row["timestamp"] == "2026-12-08T10:11:12.000Z"
    json.dumps(row)


def test_sample_fields_converts_an_aware_timestamp_to_utc():
    stamp = datetime(2026, 12, 8, 12, 11, 12, 345000, tzinfo=timezone(timedelta(hours=2)))
    row = sample_fields({"timestamp": stamp}, 42)
    assert row["timestamp"] == "2026-12-08T10:11:12.345Z"


def test_powermetrics_argv_is_fixed():
    assert powermetrics_argv()[:3] == ["sudo", "-n", "powermetrics"]
    argv = powermetrics_argv()
    assert "-s" in argv and "cpu_power,gpu_power,thermal,tasks" in argv
    assert "-i" in argv and argv[argv.index("-i") + 1] == "1000"
    assert "-f" in argv and "plist" in argv
    assert "--show-process-gpu" in argv
    assert "--show-process-energy" in argv
    assert "--show-process-samp-norm" in argv


def _plist(*samples: dict) -> bytes:
    if not samples:
        return b""
    return b"\0".join(plistlib.dumps(sample) for sample in samples) + b"\0"


def _sample(pid: int, cpu: int) -> dict:
    return {
        "elapsed_ns": 1_000_000_000,
        "processor": {"cpu_energy": cpu, "gpu_energy": 3, "combined_power": 1.5},
        "thermal_pressure": "Nominal",
        "gpu": {"freq_hz": 714.8, "idle_ratio": 0.98},
        "tasks": [{"pid": 7, "cputime_ms_per_s": 1}, {"pid": pid, "cputime_ms_per_s": 9}],
    }


class _Proc:
    """Stands in for powermetrics: its stdout is a pipe that ends at the last sample."""

    def __init__(self, data: bytes | None = None, chunk: int | None = None) -> None:
        stream = io.BytesIO(data or b"")
        if chunk is not None:
            original = stream.read1
            stream.read1 = lambda size: original(min(size, chunk))
        self.stdout = stream
        self.calls: list[str] = []
        self.poll_result: int | None = None

    def poll(self):
        return self.poll_result

    def terminate(self) -> None:
        self.calls.append("terminate")

    def wait(self, timeout=None) -> int:
        self.calls.append("wait")
        self.poll_result = 0
        return 0


def _plist(*samples: dict) -> bytes:
    if not samples:
        return b""
    return b"\0".join(plistlib.dumps(sample) for sample in samples) + b"\0"


def _sample(pid: int, cpu: int) -> dict:
    return {
        "elapsed_ns": 1_000_000_000,
        "processor": {"cpu_energy": cpu, "gpu_energy": 3, "combined_power": 1.5},
        "thermal_pressure": "Nominal",
        "gpu": {"freq_hz": 714.8, "idle_ratio": 0.98},
        "tasks": [{"pid": 7, "cputime_ms_per_s": 1}, {"pid": pid, "cputime_ms_per_s": 9}],
    }


def _supervise_with_fake_powermetrics(
    monkeypatch, tmp_path: Path, alive: list[bool], data, process=None
):
    process = process or _Proc(data)
    argvs: list[list[str]] = []

    def popen(argv, **kwargs):
        argvs.append(list(argv))
        assert kwargs["stdout"] == subprocess.PIPE
        return process

    monkeypatch.setattr("mlx_router.resources.subprocess.Popen", popen)
    monkeypatch.setattr("mlx_router.resources._alive", lambda _pid: bool(alive) and alive.pop(0))
    slept: list[float] = []
    jsonl = tmp_path / "resources.jsonl"
    supervise(999999, jsonl, sleep=slept.append)
    rows = [json.loads(line) for line in jsonl.read_text().splitlines()] if jsonl.exists() else []
    return argvs, process.calls, slept, rows


def test_supervise_tails_30_seconds_when_the_parent_is_already_gone(tmp_path, monkeypatch):
    # The brief's test calls supervise unmocked, which would run sudo; the tail is what it checks.
    process = _Proc()
    monkeypatch.setattr("mlx_router.resources.subprocess.Popen", lambda _argv, **_kw: process)
    slept: list[float] = []
    supervise(pid=999999, jsonl_path=tmp_path / "resources.jsonl", sleep=slept.append)
    assert slept == [30.0]
    assert process.calls == ["terminate", "wait"]
    assert not (tmp_path / "resources.jsonl").exists()


def test_supervise_without_powermetrics_does_not_sleep_or_write(tmp_path, monkeypatch):
    monkeypatch.setattr("mlx_router.resources.launch_powermetrics", lambda: None)
    slept: list[float] = []
    supervise(999999, tmp_path / "r.jsonl", sleep=slept.append)
    assert slept == []
    assert not (tmp_path / "r.jsonl").exists()


def test_supervise_waits_for_the_pid_then_tails_and_converts(tmp_path, monkeypatch):
    argvs, calls, slept, rows = _supervise_with_fake_powermetrics(
        monkeypatch, tmp_path, [True, True], _plist(_sample(999999, 10), _sample(999999, 20))
    )
    assert argvs == [powermetrics_argv()]
    assert slept == [1.0, 1.0, 30.0]
    assert calls == ["terminate", "wait"]
    assert [row["cpu_energy_mj"] for row in rows] == [10, 20]
    assert {row["pid"] for row in rows} == {999999}
    assert rows[0]["process_cpu_ms_per_s"] == 9
    assert rows[0]["combined_power_mw"] == 1.5


def test_supervise_keeps_this_pids_task_and_leaves_a_missing_plist_empty(tmp_path, monkeypatch):
    _argvs, _calls, _slept, rows = _supervise_with_fake_powermetrics(
        monkeypatch, tmp_path, [], _plist(_sample(42, 10))
    )
    assert [row["cpu_energy_mj"] for row in rows] == [10]
    assert rows[0]["process_cpu_ms_per_s"] is None


def test_supervise_converts_a_truncated_plist(tmp_path, monkeypatch):
    data = _plist(_sample(999999, 10), _sample(999999, 20))
    # Two tabs of indent open a top-level sample; cut inside the second one.
    cut = data.rindex(b"\n\t\t<dict>")
    _argvs, _calls, _slept, rows = _supervise_with_fake_powermetrics(
        monkeypatch, tmp_path, [], data[:cut] + b"\n\t\t<dict><key>elapsed_ns</key>"
    )
    assert [row["cpu_energy_mj"] for row in rows] == [10]
    assert not (tmp_path / "sample.plist").exists()


def test_supervise_appends_samples_as_they_arrive_over_short_reads(tmp_path, monkeypatch):
    data = _plist(_sample(999999, 10), _sample(999999, 20))
    # 100 bytes a read splits tags and keys across reads.
    _argvs, _calls, slept, rows = _supervise_with_fake_powermetrics(
        monkeypatch, tmp_path, [True], data, process=_Proc(data, chunk=100)
    )
    assert slept == [1.0, 30.0]
    assert [row["cpu_energy_mj"] for row in rows] == [10, 20]
    assert [row["process_cpu_ms_per_s"] for row in rows] == [9, 9]


def test_supervise_reads_nul_separated_plists_without_a_samples_key(tmp_path, monkeypatch):
    first = _sample(999999, 10)
    second = _sample(999999, 20)
    data = plistlib.dumps(first) + b"\0" + plistlib.dumps(second) + b"\0"
    assert b"<key>samples</key>" not in data
    _argvs, _calls, _slept, rows = _supervise_with_fake_powermetrics(
        monkeypatch, tmp_path, [], data
    )
    assert len(rows) == 2
    assert [row["cpu_energy_mj"] for row in rows] == [10, 20]
    assert rows[0]["process_cpu_ms_per_s"] == 9
    assert not (tmp_path / "sample.plist").exists()


def test_supervise_skips_an_unparseable_sample(tmp_path, monkeypatch):
    broken = (
        b"<?xml version='1.0'?><plist version='1.0'><dict>"
        b"<key>elapsed_ns</key><bogus/></dict></plist>"
    )
    data = _plist(_sample(999999, 10)) + broken + b"\0" + _plist(_sample(999999, 30))
    _argvs, _calls, _slept, rows = _supervise_with_fake_powermetrics(
        monkeypatch, tmp_path, [], data
    )
    assert [row["cpu_energy_mj"] for row in rows] == [10, 30]


def test_supervise_keeps_sampling_after_a_failed_append(tmp_path, monkeypatch, capsys):
    real = resources.append_jsonl
    failed: list[str] = []

    def append(path, record):
        if record["cpu_energy_mj"] == 10:
            failed.append("once")
            raise OSError("disk")
        real(path, record)

    monkeypatch.setattr(resources, "append_jsonl", append)
    _argvs, _calls, _slept, rows = _supervise_with_fake_powermetrics(
        monkeypatch, tmp_path, [True], _plist(_sample(999999, 10), _sample(999999, 20))
    )
    assert failed == ["once"]
    assert [row["cpu_energy_mj"] for row in rows] == [20]
    assert "analytics append failed: disk" in capsys.readouterr().err


def test_supervise_reports_powermetrics_dying_after_start(tmp_path, monkeypatch, capsys):
    # It is running when the start grace window ends, then dies with this code.
    process = _Proc(_plist(_sample(999999, 10)))
    process.poll_result = 3
    monkeypatch.setattr(resources, "launch_powermetrics", lambda: process)
    monkeypatch.setattr(resources, "_alive", lambda _pid: True)
    slept: list[float] = []
    jsonl = tmp_path / "resources.jsonl"
    supervise(999999, jsonl, sleep=slept.append)
    calls = process.calls
    rows = [json.loads(line) for line in jsonl.read_text().splitlines()]
    assert slept == []
    assert calls == ["wait"]
    assert [row["cpu_energy_mj"] for row in rows] == [10]
    assert "resource sampling stopped: exit code 3" in capsys.readouterr().err


def _forbid_sudo(*_args, **_kwargs):
    raise AssertionError("sudo must not run")


def test_terminate_permission_error_kills_via_sudo_and_joins_reader(tmp_path, monkeypatch):
    process = _Proc(_plist(_sample(999999, 11)))
    process.pid = 5150
    waits = {"n": 0}

    def terminate() -> None:
        process.calls.append("terminate")
        raise PermissionError("setuid")

    def wait(timeout=None):
        process.calls.append("wait")
        waits["n"] += 1
        if waits["n"] == 1:
            raise subprocess.TimeoutExpired("powermetrics", timeout)
        process.poll_result = 0
        return 0

    process.terminate = terminate
    process.wait = wait
    killed: list[tuple[int, int]] = []

    def sudo_kill(pid: int, sig: int) -> None:
        killed.append((pid, int(sig)))
        if int(sig) == signal.SIGTERM:
            raise OSError("kill failed")

    joined = {"ok": False}
    real_thread = threading.Thread

    class _Thread(real_thread):
        def join(self, timeout=None):
            joined["ok"] = True
            return super().join(timeout)

    monkeypatch.setattr(resources, "_sudo_kill", sudo_kill)
    monkeypatch.setattr(resources.subprocess, "run", _forbid_sudo)
    monkeypatch.setattr(resources.threading, "Thread", _Thread)
    monkeypatch.setattr(resources, "launch_powermetrics", lambda: process)
    supervise(999999, tmp_path / "resources.jsonl", sleep=lambda _seconds: None)
    assert killed == [(5150, int(signal.SIGTERM)), (5150, int(signal.SIGKILL))]
    assert joined["ok"] is True
    rows = [json.loads(line) for line in (tmp_path / "resources.jsonl").read_text().splitlines()]
    assert [row["cpu_energy_mj"] for row in rows] == [11]


def test_exited_powermetrics_is_not_killed(tmp_path, monkeypatch):
    process = _Proc()
    process.poll_result = 0
    process.pid = 5150
    killed: list[tuple[int, int]] = []
    monkeypatch.setattr(resources, "_sudo_kill", lambda pid, sig: killed.append((pid, int(sig))))
    monkeypatch.setattr(resources.subprocess, "run", _forbid_sudo)
    monkeypatch.setattr(resources, "launch_powermetrics", lambda: process)
    supervise(999999, tmp_path / "resources.jsonl", sleep=lambda _seconds: None)
    assert killed == []
    assert process.calls == ["wait"]


def test_start_sidecar_writes_the_header_then_spawns_a_session(tmp_path, monkeypatch):
    project = tmp_path / "realy-mono"
    project.mkdir()
    seen: list[tuple[list[str], dict]] = []
    process = object()

    def popen(argv, **kwargs):
        seen.append((list(argv), kwargs))
        return process

    monkeypatch.setattr("mlx_router.resources.subprocess.Popen", popen)
    monkeypatch.setattr("mlx_router.resources.utc_now", lambda: "2026-12-07T10:00:00.000Z")
    assert start_sidecar(str(project), MODEL, 4242, tmp_path) is process
    argv, kwargs = seen[0]
    directory = package_dir(str(project), MODEL, tmp_path)
    jsonl = directory / "resources.jsonl"
    assert argv[:4] == [sys.executable, "-m", "mlx_router.resources", "supervise"]
    assert kwargs["start_new_session"] is True
    assert argv[argv.index("--pid") + 1] == "4242"
    assert "--plist" not in argv
    assert not (directory / "resources.plist").exists()
    assert Path(argv[argv.index("--jsonl") + 1]) == jsonl
    assert jsonl.read_text().splitlines() == [
        json.dumps(
            {
                "event": "start",
                "ts": "2026-12-07T10:00:00.000Z",
                "model": MODEL,
                "project": str(project),
                "pid": 4242,
            }
        )
    ]


def test_supervise_command_line(tmp_path, monkeypatch):
    called: dict = {}

    def fake(pid, jsonl_path):
        called.update(pid=pid, jsonl=jsonl_path)

    monkeypatch.setattr("mlx_router.resources.supervise", fake)
    resources_main(
        [
            "supervise",
            "--pid",
            "17",
            "--jsonl",
            str(tmp_path / "r.jsonl"),
        ]
    )
    assert called == {"pid": 17, "jsonl": tmp_path / "r.jsonl"}


def test_launch_powermetrics_pipes_powermetrics_stdout(tmp_path, monkeypatch):
    captured: dict = {}
    process = _Proc()

    def popen(argv, **kwargs):
        captured["argv"] = list(argv)
        captured["stdout"] = kwargs["stdout"]
        captured["stderr"] = kwargs.get("stderr")
        return process

    monkeypatch.setattr("mlx_router.resources.subprocess.Popen", popen)
    assert launch_powermetrics() is process
    assert captured["argv"] == powermetrics_argv()
    assert captured["stdout"] == subprocess.PIPE
    # proc_pidpath failures and "Second underflow occured." are powermetrics stderr.
    assert captured["stderr"] == subprocess.DEVNULL


def test_sudo_failure_is_reported(monkeypatch, capsys):
    class _Proc:
        def poll(self):
            return 1

    monkeypatch.setattr(
        "mlx_router.resources.subprocess.Popen",
        lambda argv, **_kwargs: _Proc(),
    )
    assert launch_powermetrics() is None
    assert "resource sampling did not start" in capsys.readouterr().err


def _mx(*, probes: bool = True):
    class _Mx:
        def set_memory_limit(self, _nbytes: int) -> None:
            return None

        def set_cache_limit(self, _nbytes: int) -> None:
            return None

        def clear_cache(self) -> None:
            return None

        def get_active_memory(self) -> int:
            return 1

        def get_cache_memory(self) -> int:
            return 2

        def get_peak_memory(self) -> int:
            return 3

    if not probes:
        del _Mx.get_active_memory, _Mx.get_cache_memory, _Mx.get_peak_memory
    return _Mx()


def _config(tmp_path: Path, project: Path | None) -> Config:
    return Config(
        model=MODEL,
        max_memory_gb=4,
        ttl_seconds=30.0,
        port=8081,
        cache_dir=tmp_path / "cache",
        project=project,
    )


def test_sudo_failure_does_not_fail_serve(tmp_path, monkeypatch, capsys):
    _home(monkeypatch, tmp_path)
    monkeypatch.setenv("MLX_ROUTER_ANALYTICS_ROOT", str(tmp_path / "root"))
    project = tmp_path / "realy-mono"
    project.mkdir()
    order: list[str] = []

    def popen(argv, **kwargs):
        order.append(argv[0])
        assert kwargs.get("start_new_session") is True
        return object()

    monkeypatch.setattr("mlx_router.resources.subprocess.Popen", popen)
    real_stop = MetalSampler.stop

    def stop(self):
        order.append("metal-stop")
        real_stop(self)

    monkeypatch.setattr(MetalSampler, "stop", stop)
    monkeypatch.setattr(main_mod, "load_embedder", lambda *_args, **_kwargs: _Embedder(order))

    def serve_http(_app, _host, _port):
        order.append("http")

    deps = Deps(_snapshot_download(), _mx(), serve_http)
    assert serve(_config(tmp_path, project), deps) == 0
    assert order[0].endswith("python") or "python" in order[0]
    assert order.index("metal-stop") < order.index("close")
    assert "http" in order
    assert "resource sampling did not start" not in capsys.readouterr().err
    directory = package_dir(str(project), MODEL, tmp_path / "root")
    metal = [json.loads(line) for line in (directory / "metal.jsonl").read_text().splitlines()]
    assert metal and metal[0]["active_bytes"] == 1 and metal[0]["peak_bytes"] == 3
    header = json.loads((directory / "resources.jsonl").read_text().splitlines()[0])
    assert header["event"] == "start"
    assert header["project"] == str(project)
    assert header["model"] == MODEL


def test_serve_without_project_starts_no_observer(tmp_path, monkeypatch):
    _home(monkeypatch, tmp_path)
    started: list[str] = []

    def sidecar(*_args, **_kwargs):
        started.append("sidecar")

    def metal(*_args, **_kwargs):
        started.append("metal")

    monkeypatch.setattr(main_mod, "start_sidecar", sidecar)
    monkeypatch.setattr(MetalSampler, "start", metal)
    monkeypatch.setattr(MetalSampler, "start", metal)
    seen: dict = {}
    real_create = main_mod.create_app

    def capture_app(model_id, queue, *args, **kwargs):
        seen["analytics"] = kwargs["analytics"]
        return real_create(model_id, queue, *args, **kwargs)

    monkeypatch.setattr(main_mod, "create_app", capture_app)
    monkeypatch.setattr(main_mod, "load_embedder", lambda *_a, **_k: _Embedder([]))
    deps = Deps(_snapshot_download(), _mx(), lambda _app, _host, _port: None)
    assert serve(_config(tmp_path, None), deps) == 0
    assert started == []
    assert seen["analytics"] is None


def test_serve_passes_the_normalized_project_to_the_app(tmp_path, monkeypatch):
    _home(monkeypatch, tmp_path)
    monkeypatch.setenv("MLX_ROUTER_ANALYTICS_ROOT", str(tmp_path / "root"))
    project = tmp_path / "realy-mono"
    project.mkdir()
    seen: dict = {}
    real_create = main_mod.create_app

    def capture_app(model_id, queue, *args, **kwargs):
        seen["analytics"] = kwargs["analytics"]
        return real_create(model_id, queue, *args, **kwargs)

    monkeypatch.setattr(main_mod, "create_app", capture_app)
    monkeypatch.setattr("mlx_router.resources.subprocess.Popen", lambda _argv, **_kwargs: object())
    monkeypatch.setattr(main_mod, "load_embedder", lambda *_a, **_k: _Embedder([]))
    deps = Deps(_snapshot_download(), _mx(probes=False), lambda _app, _host, _port: None)
    config = Config(
        model=MODEL,
        max_memory_gb=4,
        ttl_seconds=30.0,
        port=8081,
        cache_dir=tmp_path / "cache",
        project=project / ".." / "realy-mono",
    )
    assert serve(config, deps) == 0
    assert seen["analytics"] == (str(project), MODEL)
    directory = package_dir(str(project), MODEL, tmp_path / "root")
    header = json.loads((directory / "resources.jsonl").read_text().splitlines()[0])
    assert header["project"] == str(project)


def test_serve_without_metal_probes_starts_only_the_sidecar(tmp_path, monkeypatch):
    _home(monkeypatch, tmp_path)
    monkeypatch.setenv("MLX_ROUTER_ANALYTICS_ROOT", str(tmp_path / "root"))
    project = tmp_path / "realy-mono"
    project.mkdir()
    started: list[str] = []
    monkeypatch.setattr("mlx_router.resources.subprocess.Popen", lambda _argv, **_kwargs: object())

    def metal(*_args, **_kwargs):
        started.append("metal")

    monkeypatch.setattr(MetalSampler, "start", metal)
    monkeypatch.setattr(MetalSampler, "start", metal)
    monkeypatch.setattr(main_mod, "load_embedder", lambda *_a, **_k: _Embedder([]))
    deps = Deps(_snapshot_download(), _mx(probes=False), lambda _app, _host, _port: None)
    assert serve(_config(tmp_path, project), deps) == 0
    assert started == []


def test_sidecar_spawn_failure_does_not_fail_serve(tmp_path, monkeypatch, capsys):
    _home(monkeypatch, tmp_path)
    monkeypatch.setenv("MLX_ROUTER_ANALYTICS_ROOT", str(tmp_path / "root"))
    project = tmp_path / "realy-mono"
    project.mkdir()
    started: list[str] = []
    real_start = MetalSampler.start

    def start(*args, **kwargs):
        started.append("metal")
        return real_start(*args, **kwargs)

    def popen(_argv, **_kwargs):
        raise OSError("spawn")

    monkeypatch.setattr("mlx_router.resources.subprocess.Popen", popen)
    monkeypatch.setattr(MetalSampler, "start", start)
    monkeypatch.setattr(main_mod, "load_embedder", lambda *_args, **_kwargs: _Embedder([]))
    deps = Deps(_snapshot_download(), _mx(), lambda _app, _host, _port: None)
    assert serve(_config(tmp_path, project), deps) == 0
    assert started == ["metal"]
    assert "resource sampling could not start: spawn" in capsys.readouterr().err
    directory = package_dir(str(project), MODEL, tmp_path / "root")
    metal = [json.loads(line) for line in (directory / "metal.jsonl").read_text().splitlines()]
    assert metal and metal[0]["active_bytes"] == 1


def test_resources_header_oserror_still_starts_metal(tmp_path, monkeypatch, capsys):
    _home(monkeypatch, tmp_path)
    monkeypatch.setenv("MLX_ROUTER_ANALYTICS_ROOT", str(tmp_path / "root"))
    project = tmp_path / "realy-mono"
    project.mkdir()
    started: list[str] = []
    real_start = MetalSampler.start

    def start(*args, **kwargs):
        started.append("metal")
        return real_start(*args, **kwargs)

    def append(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("mlx_router.resources.append_jsonl", append)
    monkeypatch.setattr(MetalSampler, "start", start)
    monkeypatch.setattr(main_mod, "load_embedder", lambda *_args, **_kwargs: _Embedder([]))
    deps = Deps(_snapshot_download(), _mx(), lambda _app, _host, _port: None)
    assert serve(_config(tmp_path, project), deps) == 0
    assert started == ["metal"]
    assert "resource sampling could not start: disk full" in capsys.readouterr().err
    directory = package_dir(str(project), MODEL, tmp_path / "root")
    metal = [json.loads(line) for line in (directory / "metal.jsonl").read_text().splitlines()]
    assert metal and metal[0]["active_bytes"] == 1


class _Embedder:
    def __init__(self, order: list[str]) -> None:
        self._order = order

    def tokenize(self, texts: list[str]) -> list[list[int]]:
        return [[1] for _text in texts]

    def embed(self, ids: list[list[int]]) -> list[list[float]]:
        return [[0.0] for _row in ids]

    def close(self) -> None:
        self._order.append("close")

    width = 2
    max_length = 100
    vocab_size = 100


def _snapshot_download():
    def download(*, repo_id: str, cache_dir: str) -> str:
        snapshot = Path(cache_dir) / repo_id
        snapshot.mkdir(parents=True)
        (snapshot / "model.safetensors").write_bytes(b"x")
        return str(snapshot)

    return download


def _home(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
