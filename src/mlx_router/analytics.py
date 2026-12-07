import hashlib
import json
import os
import posixpath
import sys
import threading
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

QUERY_PREFIX = "search_query: "
DOCUMENT_PREFIX = "search_document: "


def package_dir(project: str, model: str, root: Path | None = None) -> Path:
    if root is None:
        default = Path.home() / ".local/share/mlx-router/analytics"
        root = Path(os.environ.get("MLX_ROUTER_ANALYTICS_ROOT") or default)
    # The fork hashes the resolved path string, so no symlink resolution here.
    normalized = posixpath.normpath(project)
    # An empty basename would give an absolute name and escape root.
    basename = posixpath.basename(normalized) or "root"
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:8]
    return root / f"{basename}-{digest}" / model.replace("/", "__")


def classify_input(text: str) -> tuple[str, str | None]:
    if text.startswith(QUERY_PREFIX):
        return "query", None
    if not text.startswith(DOCUMENT_PREFIX):
        return "other", None
    remainder = text[len(DOCUMENT_PREFIX) :]
    file = remainder.partition("\n")[0].replace("\\", "/") if "\n" in remainder else None
    if file is not None and file.startswith("context:"):
        return "context", file
    return "document", file


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def metal_record(model: str, active: int, cache: int, peak: int) -> dict:
    return {
        "ts": utc_now(),
        "model": model,
        "active_bytes": active,
        "cache_bytes": cache,
        "peak_bytes": peak,
    }


class MetalSampler:
    def __init__(
        self, path: Path, model: str, sample: Callable[[], tuple[int, int, int]], interval: float
    ):
        self._path = path
        self._model = model
        self._sample = sample
        self._interval = interval
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="metal-sampler", daemon=True)

    @classmethod
    def start(
        cls,
        path: Path,
        model: str,
        sample: Callable[[], tuple[int, int, int]],
        interval: float = 1.0,
    ) -> "MetalSampler":
        sampler = cls(path, model, sample, interval)
        sampler._thread.start()
        return sampler

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                active, cache, peak = self._sample()
                append_jsonl(self._path, metal_record(self._model, active, cache, peak))
            except OSError as error:
                print(f"analytics append failed: {error}", file=sys.stderr)
            except Exception as error:
                print(f"metal sample failed: {error}", file=sys.stderr)
            self._stop.wait(self._interval)

    def stop(self) -> None:
        self._stop.set()
        self._thread.join()


def embed_stderr(
    kind: str,
    inputs: int | None,
    tokens: int | None,
    queue_wait_ms: int | None,
    forward_ms: int | None,
    status: int,
) -> str:
    def show(value: int | None) -> str:
        return "-" if value is None else str(value)

    return (
        f"embed kind={kind} inputs={show(inputs)} tokens={show(tokens)} "
        f"queue_wait_ms={show(queue_wait_ms)} forward_ms={show(forward_ms)} status={status}"
    )
