from __future__ import annotations

import gc
import os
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


def _score_mask(attention_mask: mx.array) -> mx.array:
    """Causal mask with pad keys removed. Shape (batch, 1, query, key)."""
    length = attention_mask.shape[1]
    query = mx.arange(length)[:, None]
    key = mx.arange(length)[None, :]
    causal = query >= key
    real_keys = attention_mask.astype(mx.bool_)[:, None, None, :]
    return causal[None, None] & real_keys


class Attention(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        dim = args.hidden_size
        self.n_heads = args.num_attention_heads
        self.n_kv_heads = args.num_key_value_heads
        head_dim = args.head_dim
        self.scale = head_dim**-0.5
        self.q_proj = nn.Linear(dim, self.n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * head_dim, dim, bias=False)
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
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.self_attn = Attention(args)
        self.mlp = MLP(args.hidden_size, args.intermediate_size)
        self.input_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        hidden = x + self.self_attn(self.input_layernorm(x), mask)
        return hidden + self.mlp(self.post_attention_layernorm(hidden))


class Qwen3Model(nn.Module):
    def __init__(self, args: ModelArgs) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [TransformerBlock(args) for _ in range(args.num_hidden_layers)]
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
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._mx = mx_module
        self._forward = model
        self.width = width
        self.max_length = max_length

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
    """Set padding_side to 'right'. Raise RuntimeError if pad_token_id is None."""
    if tokenizer.pad_token_id is None:
        raise RuntimeError("pad_token_id is None")
    tokenizer.padding_side = "right"
    return tokenizer


def drop_lm_head(weights: dict) -> dict:
    """Return a new dict without keys that start with 'lm_head'."""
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
        model = Qwen3Model(config.args)
        if config.quant_bits is not None:
            nn.quantize(
                model,
                bits=config.quant_bits,
                group_size=config.quant_group_size,
            )
        weights: dict = {}
        for path in sorted(Path(snapshot).glob("*.safetensors")):
            weights.update(mx_module.load(path))
        renamed: dict = {}
        for key, value in weights.items():
            if key.startswith("model."):
                key = key[len("model.") :]
            renamed[key] = value
        model.load_weights(list(drop_lm_head(renamed).items()))
        from transformers import AutoTokenizer

        tokenizer = prepare_tokenizer(AutoTokenizer.from_pretrained(str(snapshot)))
        embedder = Qwen3Embedder(
            model,
            tokenizer,
            mx_module,
            width=config.args.hidden_size,
            max_length=max_length,
        )
        mx_module.eval(model.parameters())
        embedder._forward = mx_module.compile(lambda ids, mask: model(ids, mask))
        return embedder
