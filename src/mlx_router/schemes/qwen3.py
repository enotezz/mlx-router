from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

# We use the tokenizer only. Transformers warns when PyTorch is absent.
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

from mlx_router.errors import InputTooLong
from mlx_router.schemes.config import ModelArgs, ModelConfig

_BUCKET_EDGES = (32, 64, 128, 256, 512, 1024, 2048)


def bucket_length(length: int, max_length: int) -> int:
    edges = [edge for edge in _BUCKET_EDGES if edge <= max_length]
    power = 4096
    while power <= max_length:
        edges.append(power)
        power *= 2
    if not edges or edges[-1] != max_length:
        edges.append(max_length)
    for edge in edges:
        if length <= edge:
            return edge
    return edges[-1]


@dataclass(frozen=True)
class AffineQuant:
    bits: int
    group_size: int
    paths: frozenset[str]


def quantized_paths(weights: dict) -> frozenset[str]:
    suffix = ".scales"
    return frozenset(key[: -len(suffix)] for key in weights if key.endswith(suffix))


def affine_shell_linear(
    input_dims: int, output_dims: int, quant: AffineQuant
) -> nn.QuantizedLinear:
    layer = nn.QuantizedLinear.__new__(nn.QuantizedLinear)
    nn.Module.__init__(layer)
    layer.group_size = quant.group_size
    layer.bits = quant.bits
    layer.mode = "affine"
    groups = input_dims // quant.group_size
    packed = input_dims * quant.bits // 32
    layer.weight = mx.zeros((output_dims, packed), dtype=mx.uint32)
    layer.scales = mx.zeros((output_dims, groups), dtype=mx.float32)
    layer.biases = mx.zeros((output_dims, groups), dtype=mx.float32)
    layer.freeze()
    return layer


def affine_shell_embedding(
    num_embeddings: int, dims: int, quant: AffineQuant
) -> nn.QuantizedEmbedding:
    layer = nn.QuantizedEmbedding.__new__(nn.QuantizedEmbedding)
    nn.Module.__init__(layer)
    layer.group_size = quant.group_size
    layer.bits = quant.bits
    layer.mode = "affine"
    groups = dims // quant.group_size
    packed = dims * quant.bits // 32
    layer.weight = mx.zeros((num_embeddings, packed), dtype=mx.uint32)
    layer.scales = mx.zeros((num_embeddings, groups), dtype=mx.float32)
    layer.biases = mx.zeros((num_embeddings, groups), dtype=mx.float32)
    layer.num_embeddings = num_embeddings
    layer.dims = dims
    layer.freeze()
    return layer


def _projection(
    path: str,
    input_dims: int,
    output_dims: int,
    quant: AffineQuant | None,
) -> nn.Linear | nn.QuantizedLinear:
    if quant is not None and path in quant.paths:
        return affine_shell_linear(input_dims, output_dims, quant)
    return nn.Linear(input_dims, output_dims, bias=False)


def _score_mask(attention_mask: mx.array) -> mx.array:
    """Causal mask with pad keys removed. Shape (batch, 1, query, key)."""
    length = attention_mask.shape[1]
    query = mx.arange(length)[:, None]
    key = mx.arange(length)[None, :]
    causal = query >= key
    real_keys = attention_mask.astype(mx.bool_)[:, None, None, :]
    return causal[None, None] & real_keys


class Attention(nn.Module):
    def __init__(
        self,
        args: ModelArgs,
        quant: AffineQuant | None = None,
        path: str = "",
    ) -> None:
        super().__init__()
        dim = args.hidden_size
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        head_dim = args.head_dim
        self.scale = head_dim**-0.5
        self.q_proj = _projection(f"{path}.q_proj", dim, self.n_heads * head_dim, quant)
        self.k_proj = _projection(f"{path}.k_proj", dim, self.n_kv_heads * head_dim, quant)
        self.v_proj = _projection(f"{path}.v_proj", dim, self.n_kv_heads * head_dim, quant)
        self.o_proj = _projection(f"{path}.o_proj", self.n_heads * head_dim, dim, quant)
        self.q_norm = nn.RMSNorm(head_dim, eps=args.rms_norm_eps)
        self.k_norm = nn.RMSNorm(head_dim, eps=args.rms_norm_eps)
        self.rope = nn.RoPE(head_dim, traditional=False, base=args.rope_theta)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        batch, length, _ = x.shape
        queries = self.q_proj(x)
        keys = self.k_proj(x)
        values = self.v_proj(x)
        queries = self.q_norm(queries.reshape(batch, length, self.n_heads, -1)).transpose(
            0, 2, 1, 3
        )
        keys = self.k_norm(keys.reshape(batch, length, self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        values = values.reshape(batch, length, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        queries = self.rope(queries)
        keys = self.rope(keys)
        output = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return self.o_proj(output)


class MLP(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        quant: AffineQuant | None = None,
        path: str = "",
    ) -> None:
        super().__init__()
        self.gate_proj = _projection(f"{path}.gate_proj", dim, hidden_dim, quant)
        self.up_proj = _projection(f"{path}.up_proj", dim, hidden_dim, quant)
        self.down_proj = _projection(f"{path}.down_proj", hidden_dim, dim, quant)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(
        self,
        args: ModelArgs,
        quant: AffineQuant | None = None,
        path: str = "",
    ) -> None:
        super().__init__()
        self.self_attn = Attention(args, quant, f"{path}.self_attn")
        self.mlp = MLP(args.hidden_size, args.intermediate_size, quant, f"{path}.mlp")
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        hidden = x + self.self_attn(self.input_layernorm(x), mask)
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class Qwen3Model(nn.Module):
    def __init__(self, args: ModelArgs, quant: AffineQuant | None = None) -> None:
        super().__init__()
        if quant is not None and "embed_tokens" in quant.paths:
            self.embed_tokens = affine_shell_embedding(args.vocab_size, args.hidden_size, quant)
        else:
            self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [
            TransformerBlock(args, quant, f"layers.{index}")
            for index in range(args.num_hidden_layers)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, input_ids: mx.array, attention_mask: mx.array) -> mx.array:
        """Hidden states, shape (batch, sequence, hidden_size). No lm_head."""
        hidden = self.embed_tokens(input_ids)
        mask = _score_mask(attention_mask)
        for layer in self.layers:
            hidden = layer(hidden, mask)
        return self.norm(hidden)


class Qwen3Embedder:
    def __init__(
        self,
        model: object,
        tokenizer: object,
        mx_module: object,
        *,
        width: int,
        max_length: int,
        vocab_size: int,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._mx = mx_module
        self._forward = model
        self.width = width
        self.max_length = max_length
        self.vocab_size = vocab_size

    def tokenize(self, texts: list[str]) -> list[list[int]]:
        encoded = self._tokenizer(
            texts,
            add_special_tokens=True,
            padding=False,
            truncation=False,
        )
        return encoded["input_ids"]

    def embed(self, batch: list[list[int]]) -> list[list[float]]:
        if any(len(row) > self.max_length for row in batch):
            raise InputTooLong("input longer than max_length")
        pad_id = self._tokenizer.pad_token_id
        padded_length = bucket_length(max(len(row) for row in batch), self.max_length)
        ids = [row + [pad_id] * (padded_length - len(row)) for row in batch]
        mask = [[1] * len(row) + [0] * (padded_length - len(row)) for row in batch]
        hidden = self._forward(self._mx.array(ids), self._mx.array(mask))
        index = self._mx.array(mask).sum(axis=-1) - 1
        pooled = hidden[self._mx.arange(len(batch)), index]
        norm = self._mx.sqrt(self._mx.sum(pooled * pooled, axis=-1, keepdims=True))
        pooled = pooled / norm
        self._mx.eval(pooled)
        return pooled.tolist()

    def close(self) -> None:
        self._model = None
        self._forward = None
        self._tokenizer = None
        self._mx.clear_cache()
        gc.collect()


def prepare_tokenizer(tokenizer: object) -> object:
    if tokenizer.pad_token_id is None:
        raise RuntimeError("pad_token_id is None")
    return tokenizer


def drop_lm_head(weights: dict) -> dict:
    return {key: value for key, value in weights.items() if not key.startswith("lm_head")}


class Qwen3Scheme:
    model_type = "qwen3"

    def load(
        self,
        snapshot: Path,
        config: ModelConfig,
        *,
        max_length: int,
        mx_module: object,
    ) -> Qwen3Embedder:
        weights: dict = {}
        for path in sorted(Path(snapshot).glob("*.safetensors")):
            weights.update(mx_module.load(path))
        renamed: dict = {}
        for key, value in weights.items():
            if key.startswith("model."):
                key = key[len("model.") :]
            renamed[key] = value
        renamed = drop_lm_head(renamed)
        if config.quant_bits is None:
            quant = None
        else:
            quant = AffineQuant(
                config.quant_bits,
                config.quant_group_size,
                quantized_paths(renamed),
            )
        model = Qwen3Model(config.args, quant)
        model.load_weights(list(renamed.items()))
        from transformers import AutoTokenizer

        tokenizer = prepare_tokenizer(AutoTokenizer.from_pretrained(str(snapshot)))
        embedder = Qwen3Embedder(
            model,
            tokenizer,
            mx_module,
            width=config.args.hidden_size,
            max_length=max_length,
            vocab_size=config.args.vocab_size,
        )
        mx_module.eval(model.parameters())
        embedder._forward = mx_module.compile(lambda ids, mask: model(ids, mask))
        return embedder
