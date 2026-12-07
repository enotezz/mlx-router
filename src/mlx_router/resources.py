"""CPU and GPU sampling sidecar: streams powermetrics until the router pid is gone."""

from __future__ import annotations

import argparse
import os
import os.path
import plistlib
import re
import subprocess
import sys
import threading
import time
import xml.parsers.expat
from collections.abc import Callable
from pathlib import Path

from mlx_router.analytics import append_jsonl, package_dir, utc_now

TAIL_SECONDS = 30.0
POLL_SECONDS = 1.0
START_GRACE_SECONDS = 0.5
STOP_GRACE_SECONDS = 5.0
READ_BYTES = 65536
# One sample is tens of KB; a longer open tail is output that is not samples.
TAIL_LIMIT_BYTES = 16 * 1024 * 1024
_SAMPLES_KEY = b"<key>samples</key>"
_ARRAY_OPEN = b"<array>"


def _field(mapping: object, key: str) -> object:
    return mapping.get(key) if isinstance(mapping, dict) else None


def _first(*values: object) -> object:
    for value in values:
        if value is not None:
            return value
    return None


def sample_fields(sample: dict, pid: int) -> dict:
    processor = _field(sample, "processor")
    gpu = _field(sample, "gpu")
    task: dict = {}
    for candidate in sample.get("tasks") or ():
        if isinstance(candidate, dict) and candidate.get("pid") == pid:
            task = candidate
    return {
        "elapsed_ns": sample.get("elapsed_ns"),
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
        "cpu_power,gpu_power,thermal",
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
            powermetrics_argv(), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE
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


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
    try:
        process.wait(timeout=STOP_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


_PLIST_HEAD = b'<?xml version="1.0" encoding="UTF-8"?><plist version="1.0">\n'
_PLIST_TAIL = b"\n</plist>"
_DICT_TAG = re.compile(rb"<(/?)dict\b[^>]*>")


class _SampleReader:
    """Cut powermetrics' never-closed plist stream into whole samples.

    Only the open sample is retained, so memory does not grow with the run.
    """

    def __init__(self) -> None:
        self._tail = b""
        self._in_samples = False
        self._depth = 0
        self._scanned = 0

    def feed(self, data: bytes) -> list[dict]:
        tail = self._tail + data
        if not self._in_samples:
            key = tail.find(_SAMPLES_KEY)
            if key == -1:
                # The key may be split across reads; keep what could be its start.
                tail = tail[-(len(_SAMPLES_KEY) - 1) :]
            else:
                array = tail.find(_ARRAY_OPEN, key)
                if array != -1:
                    array += len(_ARRAY_OPEN)
                    tail = tail[array:]
                    self._in_samples = True
                    self._scanned = 0
        samples: list[dict] = []
        consumed = 0
        # Tags before _scanned are already counted; the rest may hold a tag split by a read.
        last: tuple[int, int] | None = None
        for tag in _DICT_TAG.finditer(tail, self._scanned):
            end = tag.end()
            if tag.group(1):
                self._depth -= 1
                if self._depth == 0:
                    try:
                        chunk = _PLIST_HEAD + tail[consumed:end] + _PLIST_TAIL
                        samples.append(plistlib.loads(chunk))
                    except (ValueError, xml.parsers.expat.ExpatError, IndexError):
                        pass
                    consumed = end
            else:
                self._depth += 1
            last = (end, self._depth)
        tail = tail[consumed:]
        self._scanned = last[0] - consumed if last else 0
        if len(tail) > TAIL_LIMIT_BYTES:
            tail = b""
            self._in_samples = False
            self._depth = 0
            self._scanned = 0
        self._tail = tail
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
        _stop(process)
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
