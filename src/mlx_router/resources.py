"""CPU and GPU sampling sidecar: streams powermetrics until the router pid is gone."""

from __future__ import annotations

import argparse
import os
import os.path
import plistlib
import signal
import subprocess
import sys
import threading
import time
import xml.parsers.expat
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from mlx_router.analytics import append_jsonl, package_dir, utc_now

TAIL_SECONDS = 30.0
POLL_SECONDS = 1.0
START_GRACE_SECONDS = 0.5
STOP_GRACE_SECONDS = 5.0
READ_BYTES = 65536
# One sample is tens of KB; a longer open tail is output that is not a sample.
TAIL_LIMIT_BYTES = 16 * 1024 * 1024


def _field(mapping: object, key: str) -> object:
    return mapping.get(key) if isinstance(mapping, dict) else None


def _first(*values: object) -> object:
    for value in values:
        if value is not None:
            return value
    return None


def _json_timestamp(value: object) -> object:
    # plistlib turns a powermetrics <date> into a naive datetime.
    if not isinstance(value, datetime):
        return value
    if value.tzinfo is None:
        value = value.replace(tzinfo=UTC)
    else:
        value = value.astimezone(UTC)
    return value.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def sample_fields(sample: dict, pid: int) -> dict:
    processor = _field(sample, "processor")
    gpu = _field(sample, "gpu")
    task: dict = {}
    for candidate in sample.get("tasks") or ():
        if isinstance(candidate, dict) and candidate.get("pid") == pid:
            task = candidate
    return {
        "elapsed_ns": sample.get("elapsed_ns"),
        "timestamp": _json_timestamp(sample.get("timestamp")),
        "cpu_energy_mj": _field(processor, "cpu_energy"),
        "gpu_energy_mj": _field(processor, "gpu_energy"),
        "combined_power_mw": _field(processor, "combined_power"),
        "thermal_pressure": sample.get("thermal_pressure"),
        "gpu_freq_hz": _field(gpu, "freq_hz"),
        "gpu_idle_ratio": _field(gpu, "idle_ratio"),
        "pid": pid,
        "process_cpu_ms_per_s": _first(
            task.get("cputime_ms_per_s"), task.get("cputime_sample_ms_per_s")
        ),
        "process_gpu_ms_per_s": _first(task.get("gpu_ms_per_s"), task.get("gputime_ms")),
    }


def powermetrics_argv() -> list[str]:
    return [
        "sudo",
        "-n",
        "powermetrics",
        "-s",
        "cpu_power,gpu_power,thermal,tasks",
        "-i",
        "1000",
        "-f",
        "plist",
        "--show-process-gpu",
        "--show-process-energy",
        "--show-process-samp-norm",
    ]


def launch_powermetrics() -> subprocess.Popen | None:
    """Start powermetrics with its plist on a pipe; the supervisor reads that stream."""
    try:
        process = subprocess.Popen(
            powermetrics_argv(),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            # Dead tasks print "proc_pidpath <pid> failed(0)" and
            # "Second underflow occured." on every sample.
            stderr=subprocess.DEVNULL,
        )
    except OSError as exc:
        print(f"resource sampling did not start: {exc}", file=sys.stderr)
        return None
    # `sudo -n` exits within milliseconds when root is not available.
    deadline = time.monotonic() + START_GRACE_SECONDS
    while process.poll() is None:
        if time.monotonic() >= deadline:
            return process
        time.sleep(0.05)
    print("resource sampling did not start", file=sys.stderr)
    return None


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _sudo_kill(pid: int, sig: int) -> None:
    subprocess.run(
        ["sudo", "-n", "kill", f"-{int(sig)}", str(pid)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def _wait(process: subprocess.Popen) -> bool:
    try:
        process.wait(timeout=STOP_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        return False
    return True


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        _wait(process)
        return
    denied = False
    try:
        process.terminate()
    except PermissionError:
        # The sudo child is setuid root; this process cannot signal it.
        denied = True
        try:
            _sudo_kill(process.pid, signal.SIGTERM)
        except OSError:
            pass
    if _wait(process) or process.poll() is not None:
        return
    if denied:
        try:
            _sudo_kill(process.pid, signal.SIGKILL)
        except OSError:
            pass
    else:
        try:
            process.kill()
        except PermissionError:
            try:
                _sudo_kill(process.pid, signal.SIGKILL)
            except OSError:
                pass
    _wait(process)


class _SampleReader:
    """Split powermetrics' NUL-separated plist documents into samples.

    Only the incomplete tail is retained, so memory does not grow with the run.
    """

    def __init__(self) -> None:
        self._tail = b""

    def feed(self, data: bytes) -> list[dict]:
        parts = (self._tail + data).split(b"\0")
        self._tail = parts.pop()
        if len(self._tail) > TAIL_LIMIT_BYTES:
            self._tail = b""
        samples: list[dict] = []
        for part in parts:
            document = part.strip()
            if not document:
                continue
            try:
                parsed = plistlib.loads(document)
            except (ValueError, xml.parsers.expat.ExpatError, OverflowError):
                continue
            if isinstance(parsed, dict):
                samples.append(parsed)
        return samples


def _pump(process: subprocess.Popen, jsonl_path: Path, pid: int) -> None:
    """Reader thread: append each sample as soon as powermetrics has finished it."""
    if process.stdout is None:
        return
    reader = _SampleReader()
    while True:
        try:
            data = process.stdout.read1(READ_BYTES)
        except (OSError, ValueError):
            return
        if not data:
            return
        for sample in reader.feed(data):
            try:
                append_jsonl(jsonl_path, sample_fields(sample, pid))
            except Exception as exc:
                print(f"analytics append failed: {exc}", file=sys.stderr)


def supervise(pid: int, jsonl_path: Path, sleep: Callable[[float], None] = time.sleep) -> None:
    process = launch_powermetrics()
    if process is None:
        return
    pump = threading.Thread(target=_pump, args=(process, jsonl_path, pid), daemon=True)
    pump.start()
    try:
        while _alive(pid):
            code = process.poll()
            if code is not None:
                print(f"resource sampling stopped: exit code {code}", file=sys.stderr)
                break
            sleep(POLL_SECONDS)
        else:
            sleep(TAIL_SECONDS)
    finally:
        try:
            _stop(process)
        finally:
            pump.join(timeout=STOP_GRACE_SECONDS)


def start_sidecar(
    project: str, model: str, pid: int, root: Path | None = None
) -> subprocess.Popen | None:
    directory = package_dir(project, model, root)
    jsonl_path = directory / "resources.jsonl"
    append_jsonl(
        jsonl_path,
        {
            "event": "start",
            "ts": utc_now(),
            "model": model,
            "project": project,
            "pid": pid,
        },
    )
    package_root = str(Path(__file__).resolve().parent.parent)
    environment = dict(os.environ)
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        f"{package_root}{os.pathsep}{existing}" if existing else package_root
    )
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mlx_router.resources",
            "supervise",
            "--pid",
            str(pid),
            "--jsonl",
            str(jsonl_path),
        ],
        env=environment,
        start_new_session=True,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m mlx_router.resources")
    parser.add_argument("command", choices=("supervise",))
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--jsonl", type=Path, required=True)
    args = parser.parse_args(argv)
    supervise(args.pid, args.jsonl)


if __name__ == "__main__":
    main()
