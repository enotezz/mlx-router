import json
from pathlib import Path

import pytest

from mlx_router.schemes.config import InputCapTooLarge, SchemeMissing
from mlx_router.schemes.load import load_embedder

_FIELDS = {
    "hidden_size": 32,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "intermediate_size": 64,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000,
    "vocab_size": 128,
}


class _Scheme:
    def load(self, *_args: object, **_kwargs: object) -> object:
        raise AssertionError("load")


def _snapshot(tmp_path: Path, document: dict) -> Path:
    tmp_path.joinpath("config.json").write_text(json.dumps(document))
    return tmp_path


def test_load_embedder_checks_gates_before_scheme_load(tmp_path):
    snapshot = _snapshot(
        tmp_path,
        {**_FIELDS, "model_type": "qwen3", "max_position_embeddings": 8},
    )
    with pytest.raises(InputCapTooLarge):
        load_embedder(
            snapshot,
            max_length=9,
            mx_module=object(),
            entries=[("qwen3", _Scheme)],
        )


def test_load_embedder_names_a_missing_scheme(tmp_path):
    snapshot = _snapshot(
        tmp_path,
        {**_FIELDS, "model_type": "bert", "max_position_embeddings": 32768},
    )
    with pytest.raises(SchemeMissing, match="no embedding scheme for model_type bert"):
        load_embedder(snapshot, max_length=8, mx_module=object(), entries=[])
