from pathlib import Path

import pytest

from mlx_router.cli import parse_args


def test_spec_command_parses():
    cfg = parse_args(
        [
            "--mode",
            "embeddings",
            "--model",
            "mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ",
            "--max-memory-gb",
            "4",
            "--ttl",
            "30",
            "--port",
            "8081",
        ]
    )
    assert not hasattr(cfg, "mode")
    assert cfg.model == "mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ"
    assert cfg.max_memory_gb == 4
    assert cfg.ttl_seconds == 30
    assert cfg.port == 8081


def test_defaults_and_required_model(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    cfg = parse_args(["--mode", "embeddings", "--model", "org/name"])
    assert cfg.port == 8081
    assert cfg.ttl_seconds == 30
    assert cfg.max_memory_gb == 4
    assert cfg.cache_dir == tmp_path / ".cache" / "huggingface"


def test_chat_mode_and_missing_model_exit_2():
    with pytest.raises(SystemExit) as chat:
        parse_args(["--mode", "chat", "--model", "org/name"])
    assert chat.value.code == 2
    with pytest.raises(SystemExit) as missing:
        parse_args(["--mode", "embeddings"])
    assert missing.value.code == 2
