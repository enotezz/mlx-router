import hashlib
import json
import os
import posixpath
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
