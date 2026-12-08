from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

# We use the tokenizer only. Transformers warns when PyTorch is absent.
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

from mlx_router.buckets import bucket_length
from mlx_router.errors import InputTooLong
from mlx_router.pack import align64, pack_rows
from mlx_router.schemes.config import ModelArgs, ModelConfig

# Set by the packed-vs-unpacked speed gate. Off unless packing is at least 5% faster.
PACK_ENABLED = False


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


# On MLX 0.32.5, quantized_matmul falls behind dequantize + matmul once the
# contracted token count reaches this size, and from here the two match
# exactly on the Qwen3 projection shapes. Below it, quantized_matmul is
# faster and a few bf16 entries can disagree, so a short query stays there.
# Checkpoint weights stay quantized either way.
PREFILL_TOKEN_THRESHOLD = 1024


def _matmul_rows(x: mx.array) -> int:
    rows = 1
    for dim in x.shape[:-1]:
        rows *= int(dim)
    return rows


def dequantized_matmul(layer: nn.QuantizedLinear, x: mx.array) -> mx.array:
    weight = mx.dequantize(
        layer["weight"],
        scales=layer["scales"],
        biases=layer.get("biases"),
        group_size=layer.group_size,
        bits=layer.bits,
        mode=layer.mode,
    )
    out = mx.matmul(x, weight.swapaxes(-1, -2))
    if "bias" in layer:
        out = out + layer["bias"]
    return out


def apply_linear(layer: nn.Linear | nn.QuantizedLinear, x: mx.array) -> mx.array:
    if isinstance(layer, nn.QuantizedLinear) and _matmul_rows(x) >= PREFILL_TOKEN_THRESHOLD:
        return dequantized_matmul(layer, x)
    return layer(x)


def _segment_rope(rope: nn.RoPE, states: mx.array, ends: list[int]) -> mx.array:
    parts: list[mx.array] = []
    start = 0
    length = states.shape[2]
    for end in ends:
        parts.append(rope(states[:, :, start:end, :]))
        start = end
    if start < length:
        parts.append(rope(states[:, :, start:, :]))
    return mx.concatenate(parts, axis=2)


def _block_causal_mask(length: int, ends: list[int]) -> mx.array:
    parts: list[mx.array] = []
    start = 0
    for index, end in enumerate(ends):
        parts.append(mx.full((end - start,), index, dtype=mx.int32))
        start = end
    if start < length:
        parts.append(mx.full((length - start,), -1, dtype=mx.int32))
    segment = mx.concatenate(parts)
    query = mx.arange(length)
    key = mx.arange(length)
    same = segment[:, None] == segment[None, :]
    active = segment[:, None] >= 0
    causal = key[None, :] <= query[:, None]
    return same & active & causal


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

    def __call__(self, x: mx.array, ends: list[int] | None = None) -> mx.array:
        batch, length, _ = x.shape
        queries = apply_linear(self.q_proj, x)
        keys = apply_linear(self.k_proj, x)
        values = apply_linear(self.v_proj, x)
        queries = self.q_norm(queries.reshape(batch, length, self.n_heads, -1)).transpose(
            0, 2, 1, 3
        )
        keys = self.k_norm(keys.reshape(batch, length, self.n_kv_heads, -1)).transpose(0, 2, 1, 3)
        values = values.reshape(batch, length, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        if ends is not None and len(ends) > 1:
            queries = _segment_rope(self.rope, queries, ends)
            keys = _segment_rope(self.rope, keys, ends)
            mask: str | mx.array = _block_causal_mask(length, ends)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)
            mask = "causal"
        output = mx.fast.scaled_dot_product_attention(
            queries, keys, values, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return apply_linear(self.o_proj, output)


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
        gate = apply_linear(self.gate_proj, x)
        up = apply_linear(self.up_proj, x)
        return apply_linear(self.down_proj, nn.silu(gate) * up)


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

    def __call__(self, x: mx.array, ends: list[int] | None = None) -> mx.array:
        hidden = x + self.self_attn(self.input_layernorm(x), ends)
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

    def __call__(self, input_ids: mx.array, ends: list[int] | None = None) -> mx.array:
        """Hidden states, shape (batch, sequence, hidden_size). No lm_head."""
        hidden = self.embed_tokens(input_ids)
        for layer in self.layers:
            hidden = layer(hidden, ends)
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
        if PACK_ENABLED:
            return self._embed_packed(batch)
        pad_id = self._tokenizer.pad_token_id
        padded_length = bucket_length(max(len(row) for row in batch), self.max_length)
        ids = [row + [pad_id] * (padded_length - len(row)) for row in batch]
        mask = [[1] * len(row) + [0] * (padded_length - len(row)) for row in batch]
        hidden = self._forward(self._mx.array(ids))
        index = self._mx.array(mask).sum(axis=-1) - 1
        pooled = hidden[self._mx.arange(len(batch)), index]
        norm = self._mx.sqrt(self._mx.sum(pooled * pooled, axis=-1, keepdims=True))
        pooled = pooled / norm
        self._mx.eval(pooled)
        return pooled.tolist()

    def _embed_packed(self, batch: list[list[int]]) -> list[list[float]]:
        pad_id = self._tokenizer.pad_token_id
        vectors: list[list[float]] = [[] for _ in batch]
        for pack in pack_rows(batch, max_length=self.max_length):
            width = align64(len(pack.ids), self.max_length)
            ids = pack.ids + [pad_id] * (width - len(pack.ids))
            hidden = self._forward(self._mx.array([ids]), pack.ends)
            for source, end in zip(pack.sources, pack.ends, strict=True):
                pooled = hidden[0, end - 1]
                norm = self._mx.sqrt(self._mx.sum(pooled * pooled))
                pooled = pooled / norm
                self._mx.eval(pooled)
                vectors[source] = pooled.tolist()
        return vectors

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
        embedder._forward = mx_module.compile(lambda ids, ends=None: model(ids, ends))
        return embedder
