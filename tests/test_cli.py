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
    assert cfg.max_memory_gb == 16
    assert cfg.cache_dir == tmp_path / ".cache" / "huggingface"
    assert cfg.project is None


def test_project_must_be_an_absolute_existing_directory(tmp_path, capsys):
    root = tmp_path / "realy-mono"
    root.mkdir()
    parsed = parse_args(["--mode", "embeddings", "--model", "org/model", "--project", str(root)])
    assert parsed.project == root

    missing = tmp_path / "missing"
    with pytest.raises(SystemExit) as exc:
        parse_args(["--mode", "embeddings", "--model", "org/model", "--project", str(missing)])
    assert exc.value.code == 2

    with pytest.raises(SystemExit) as exc:
        parse_args(["--mode", "embeddings", "--model", "org/model", "--project", "realy-mono"])
    assert exc.value.code == 2
    assert parsed.project is not None

    plain = parse_args(["--mode", "embeddings", "--model", "org/model"])
    assert plain.project is None


def test_chat_mode_and_missing_model_exit_2():
    with pytest.raises(SystemExit) as chat:
        parse_args(["--mode", "chat", "--model", "org/name"])
    assert chat.value.code == 2
    with pytest.raises(SystemExit) as missing:
        parse_args(["--mode", "embeddings"])
    assert missing.value.code == 2


def test_token_caps_default_and_parse():
    cfg = parse_args(["--mode", "embeddings", "--model", "org/name"])
    assert cfg.max_input_tokens == 8192
    assert cfg.max_queue_tokens == 32768
    assert cfg.max_request_inputs == 2048
    assert cfg.max_request_tokens == 300000
    custom = parse_args(
        [
            "--mode",
            "embeddings",
            "--model",
            "org/name",
            "--max-input-tokens",
            "100",
            "--max-queue-tokens",
            "400",
            "--max-request-inputs",
            "4",
            "--max-request-tokens",
            "50",
        ]
    )
    assert custom.max_input_tokens == 100
    assert custom.max_queue_tokens == 400
    assert custom.max_request_inputs == 4
    assert custom.max_request_tokens == 50


def test_queue_cap_below_input_cap_exits_2(capsys):
    with pytest.raises(SystemExit) as caught:
        parse_args(
            [
                "--mode",
                "embeddings",
                "--model",
                "org/name",
                "--max-input-tokens",
                "100",
                "--max-queue-tokens",
                "99",
            ]
        )
    assert caught.value.code == 2
    err = capsys.readouterr().err
    assert "--max-queue-tokens" in err
    assert "--max-input-tokens" in err


def test_non_positive_token_caps_exit_2(capsys):
    with pytest.raises(SystemExit) as zero:
        parse_args(
            [
                "--mode",
                "embeddings",
                "--model",
                "org/name",
                "--max-input-tokens",
                "0",
                "--max-queue-tokens",
                "0",
            ]
        )
    assert zero.value.code == 2
    assert "at least 1" in capsys.readouterr().err
    with pytest.raises(SystemExit) as negative:
        parse_args(
            [
                "--mode",
                "embeddings",
                "--model",
                "org/name",
                "--max-input-tokens",
                "-5",
                "--max-queue-tokens",
                "-1",
            ]
        )
    assert negative.value.code == 2


def test_request_caps_do_not_have_to_track_the_queue_or_the_input_cap():
    cfg = parse_args(
        [
            "--mode",
            "embeddings",
            "--model",
            "org/name",
            "--max-input-tokens",
            "8192",
            "--max-queue-tokens",
            "8192",
            "--max-request-tokens",
            "100",
        ]
    )
    assert cfg.max_request_tokens == 100


def test_non_positive_request_caps_exit_2(capsys):
    with pytest.raises(SystemExit) as inputs:
        parse_args(
            [
                "--mode",
                "embeddings",
                "--model",
                "org/name",
                "--max-request-inputs",
                "0",
            ]
        )
    assert inputs.value.code == 2
    assert "at least 1" in capsys.readouterr().err
    with pytest.raises(SystemExit) as tokens:
        parse_args(
            [
                "--mode",
                "embeddings",
                "--model",
                "org/name",
                "--max-request-tokens",
                "0",
            ]
        )
    assert tokens.value.code == 2
    assert "at least 1" in capsys.readouterr().err


def test_socraticode_driver_requires_a_query_task(capsys):
    cfg = parse_args(
        [
            "--mode",
            "embeddings",
            "--model",
            "org/name",
            "--driver",
            "socraticode",
            "--query-task",
            "Given a code search query, retrieve relevant code snippets that answer the query",
        ]
    )
    assert cfg.driver == "socraticode"
    assert (
        cfg.query_task
        == "Given a code search query, retrieve relevant code snippets that answer the query"
    )
    spaced = parse_args(
        [
            "--mode",
            "embeddings",
            "--model",
            "org/name",
            "--driver",
            "socraticode",
            "--query-task",
            "  code  ",
        ]
    )
    assert spaced.query_task == "  code  "
    plain = parse_args(["--mode", "embeddings", "--model", "org/name"])
    assert plain.driver is None
    assert plain.query_task is None

    with pytest.raises(SystemExit) as missing:
        parse_args(["--mode", "embeddings", "--model", "org/name", "--driver", "socraticode"])
    assert missing.value.code == 2
    assert "--query-task" in capsys.readouterr().err

    with pytest.raises(SystemExit) as blank:
        parse_args(
            [
                "--mode",
                "embeddings",
                "--model",
                "org/name",
                "--driver",
                "socraticode",
                "--query-task",
                "   ",
            ]
        )
    assert blank.value.code == 2
    assert "--query-task" in capsys.readouterr().err

    with pytest.raises(SystemExit) as alone:
        parse_args(
            [
                "--mode",
                "embeddings",
                "--model",
                "org/name",
                "--query-task",
                "Given a code search query, retrieve relevant code snippets that answer the query",
            ]
        )
    assert alone.value.code == 2
    assert "--driver" in capsys.readouterr().err

    with pytest.raises(SystemExit) as unknown:
        parse_args(["--mode", "embeddings", "--model", "org/name", "--driver", "other"])
    assert unknown.value.code == 2
