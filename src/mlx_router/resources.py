"""CPU and GPU sampling sidecar: runs powermetrics until the router pid is gone."""

from __future__ import annotations

import argparse
import os
import os.path
import plistlib
import re
import subprocess
import sys
import time
import xml.parsers.expat
from collections.abc import Callable
from pathlib import Path

from mlx_router.analytics import append_jsonl, package_dir, utc_now

TAIL_SECONDS = 30.0
POLL_SECONDS = 1.0
START_GRACE_SECONDS = 0.5
STOP_GRACE_SECONDS = 5.0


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


def launch_powermetrics(plist_path: Path) -> subprocess.Popen | None:
    plist_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(plist_path, "wb") as handle:
            process = subprocess.Popen(powermetrics_argv(), stdin=subprocess.DEVNULL, stdout=handle)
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


def _complete_sample_dicts(data: bytes) -> list[dict]:
    """Read the samples of a plist powermetrics was still writing when it was stopped."""
    try:
        return plistlib.loads(data).get("samples", [])
    except (ValueError, xml.parsers.expat.ExpatError, IndexError):
        pass
    start = data.find(b"<key>samples</key>")
    if start == -1:
        return []
    start = data.find(b"<array>", start)
    if start == -1:
        return []
    start += len(b"<array>")
    samples: list[dict] = []
    depth = 0
    for tag in re.finditer(rb"<(/?)dict\b[^>]*>", data[start:]):
        if tag.group(1):
            depth -= 1
            if depth == 0:
                chunk = data[start : start + tag.end()]
                try:
                    samples.append(plistlib.loads(_PLIST_HEAD + chunk + _PLIST_TAIL))
                except (ValueError, xml.parsers.expat.ExpatError, IndexError):
                    pass
        else:
            depth += 1
    return samples


_PLIST_HEAD = b'<?xml version="1.0" encoding="UTF-8"?><plist version="1.0">\n'
_PLIST_TAIL = b"\n</plist>"


def _convert(plist_path: Path, jsonl_path: Path, pid: int) -> None:
    if not plist_path.exists():
        return
    samples = _complete_sample_dicts(plist_path.read_bytes())
    for sample in samples:
        append_jsonl(jsonl_path, sample_fields(sample, pid))


def supervise(
    pid: int,
    plist_path: Path,
    jsonl_path: Path,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    process = launch_powermetrics(plist_path)
    if process is None:
        return
    try:
        while _alive(pid):
            sleep(POLL_SECONDS)
        sleep(TAIL_SECONDS)
    finally:
        _stop(process)
        _convert(plist_path, jsonl_path, pid)


def start_sidecar(
    project: str, model: str, pid: int, root: Path | None = None
) -> subprocess.Popen | None:
    directory = package_dir(project, model, root)
    jsonl_path = directory / "resources.jsonl"
    plist_path = directory / "resources.plist"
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
            "--plist",
            str(plist_path),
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
    parser.add_argument("--plist", type=Path, required=True)
    parser.add_argument("--jsonl", type=Path, required=True)
    args = parser.parse_args(argv)
    supervise(args.pid, args.plist, args.jsonl)


if __name__ == "__main__":
    main()
