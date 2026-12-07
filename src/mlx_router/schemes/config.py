from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelArgs:
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    intermediate_size: int
    rms_norm_eps: float
    rope_theta: float
    vocab_size: int
    max_position_embeddings: int


@dataclass(frozen=True)
class ModelConfig:
    model_type: str
    args: ModelArgs
    quant_bits: int | None
    quant_group_size: int | None
    use_sliding_window: bool
    rope_scaling: object | None = None


class SchemeMissing(Exception):
    pass


class InputCapTooLarge(Exception):
    pass


class QuantUnsupported(Exception):
    pass


class UnsupportedArchitecture(Exception):
    pass


def _quant_fields(raw: object) -> tuple[int, int]:
    if isinstance(raw, dict):
        bits = raw.get("bits")
        group_size = raw.get("group_size")
        mode = raw.get("mode", "affine")
        quant_method = raw.get("quant_method", "affine")
        if (
            isinstance(bits, int)
            and isinstance(group_size, int)
            and mode == "affine"
            and quant_method == "affine"
        ):
            return bits, group_size
    raise QuantUnsupported(f"unsupported quantization {raw}")


def read_model_config(path: Path) -> ModelConfig:
    data = json.loads(Path(path).read_text())
    if "quantization" in data:
        quant_bits, quant_group_size = _quant_fields(data["quantization"])
    elif "quantization_config" in data:
        quant_bits, quant_group_size = _quant_fields(data["quantization_config"])
    else:
        quant_bits, quant_group_size = None, None
    args = ModelArgs(
        hidden_size=data["hidden_size"],
        num_hidden_layers=data["num_hidden_layers"],
        num_attention_heads=data["num_attention_heads"],
        num_key_value_heads=data["num_key_value_heads"],
        head_dim=data["head_dim"],
        intermediate_size=data["intermediate_size"],
        rms_norm_eps=data["rms_norm_eps"],
        rope_theta=data["rope_theta"],
        vocab_size=data["vocab_size"],
        max_position_embeddings=data["max_position_embeddings"],
    )
    return ModelConfig(
        model_type=data["model_type"],
        args=args,
        quant_bits=quant_bits,
        quant_group_size=quant_group_size,
        use_sliding_window=data.get("use_sliding_window", False),
        rope_scaling=data.get("rope_scaling"),
    )


def reject_if_unservable(config: ModelConfig, max_input_tokens: int) -> None:
    if config.use_sliding_window:
        raise UnsupportedArchitecture("unsupported use_sliding_window")
    if config.rope_scaling is not None:
        raise UnsupportedArchitecture("unsupported rope_scaling")
    model_max = config.args.max_position_embeddings
    if max_input_tokens > model_max:
        raise InputCapTooLarge(
            f"max input tokens {max_input_tokens} exceeds max_position_embeddings {model_max}"
        )
