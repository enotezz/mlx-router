import json
from pathlib import Path

import pytest

from mlx_router.schemes.config import (
    InputCapTooLarge,
    QuantUnsupported,
    UnsupportedArchitecture,
    read_model_config,
    reject_if_unservable,
)

DWQ = {
    "model_type": "qwen3",
    "hidden_size": 1024,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 3072,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000,
    "vocab_size": 151669,
    "max_position_embeddings": 32768,
    "quantization": {"group_size": 64, "bits": 4},
}


def _write_config(tmp_path: Path, document: dict) -> Path:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(document))
    return path


def test_reads_qwen3_shapes_and_dwq_quant(tmp_path):
    config = read_model_config(_write_config(tmp_path, DWQ))
    assert config.model_type == "qwen3"
    assert config.args.hidden_size == 1024
    assert config.args.num_hidden_layers == 28
    assert config.args.num_attention_heads == 16
    assert config.args.num_key_value_heads == 8
    assert config.args.head_dim == 128
    assert config.args.intermediate_size == 3072
    assert config.args.rms_norm_eps == 1e-6
    assert config.args.rope_theta == 1000000
    assert config.args.vocab_size == 151669
    assert config.args.max_position_embeddings == 32768
    assert config.quant_bits == 4
    assert config.quant_group_size == 64
    assert config.use_sliding_window is False
    assert config.rope_scaling is None
    assert reject_if_unservable(config, 2048) is None


def test_float_config_has_no_quant(tmp_path):
    document = {key: value for key, value in DWQ.items() if key != "quantization"}
    config = read_model_config(_write_config(tmp_path, document))
    assert config.quant_bits is None
    assert config.quant_group_size is None
    assert config.use_sliding_window is False


def test_falls_back_to_quantization_config(tmp_path):
    document = {key: value for key, value in DWQ.items() if key != "quantization"}
    document["quantization_config"] = {"bits": 4, "group_size": 64}
    config = read_model_config(_write_config(tmp_path, document))
    assert config.quant_bits == 4
    assert config.quant_group_size == 64


def test_bad_quant_names_the_value(tmp_path):
    document = dict(DWQ)
    document["quantization"] = "nf4"
    with pytest.raises(QuantUnsupported) as raised:
        read_model_config(_write_config(tmp_path, document))
    assert "nf4" in str(raised.value)


def test_omitted_mode_is_affine(tmp_path):
    config = read_model_config(_write_config(tmp_path, DWQ))
    assert config.quant_bits == 4
    assert config.quant_group_size == 64


def test_explicit_affine_mode_is_accepted(tmp_path):
    document = dict(DWQ)
    document["quantization"] = {"bits": 4, "group_size": 64, "mode": "affine"}
    config = read_model_config(_write_config(tmp_path, document))
    assert config.quant_bits == 4
    assert config.quant_group_size == 64


def test_mxfp4_mode_is_unsupported(tmp_path):
    document = dict(DWQ)
    document["quantization"] = {"bits": 4, "group_size": 64, "mode": "mxfp4"}
    with pytest.raises(QuantUnsupported) as raised:
        read_model_config(_write_config(tmp_path, document))
    assert "mxfp4" in str(raised.value)


def test_gptq_quant_method_is_unsupported(tmp_path):
    document = {key: value for key, value in DWQ.items() if key != "quantization"}
    document["quantization_config"] = {
        "bits": 4,
        "group_size": 64,
        "quant_method": "gptq",
    }
    with pytest.raises(QuantUnsupported) as raised:
        read_model_config(_write_config(tmp_path, document))
    assert "gptq" in str(raised.value)


def test_input_cap_above_model_max(tmp_path):
    config = read_model_config(_write_config(tmp_path, DWQ))
    with pytest.raises(InputCapTooLarge) as raised:
        reject_if_unservable(config, 32769)
    message = str(raised.value)
    assert "32769" in message
    assert "32768" in message


def test_sliding_window_is_rejected(tmp_path):
    document = dict(DWQ)
    document["use_sliding_window"] = True
    config = read_model_config(_write_config(tmp_path, document))
    with pytest.raises(UnsupportedArchitecture) as raised:
        reject_if_unservable(config, 2048)
    assert str(raised.value) == "unsupported use_sliding_window"


def test_null_rope_scaling_is_servable(tmp_path):
    document = dict(DWQ)
    document["rope_scaling"] = None
    config = read_model_config(_write_config(tmp_path, document))
    assert config.rope_scaling is None
    assert reject_if_unservable(config, 2048) is None


def test_rope_scaling_mapping_is_rejected(tmp_path):
    document = dict(DWQ)
    document["rope_scaling"] = {"type": "yarn", "factor": 2.0}
    config = read_model_config(_write_config(tmp_path, document))
    with pytest.raises(UnsupportedArchitecture) as raised:
        reject_if_unservable(config, 2048)
    assert str(raised.value) == "unsupported rope_scaling"
