from mlx_router.cache import resolve_snapshot


def test_resolve_snapshot_uses_cache_dir(tmp_path):
    seen = {}

    def download(repo_id, cache_dir):
        seen["repo_id"] = repo_id
        seen["cache_dir"] = cache_dir
        return tmp_path / "snapshots" / "abc"

    path = resolve_snapshot("mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ", tmp_path, download)
    assert seen == {
        "repo_id": "mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ",
        "cache_dir": str(tmp_path),
    }
    assert path == tmp_path / "snapshots" / "abc"
