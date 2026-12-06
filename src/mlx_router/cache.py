from pathlib import Path


def resolve_snapshot(model: str, cache_dir: Path, download) -> Path:
    return Path(download(repo_id=model, cache_dir=str(cache_dir)))
