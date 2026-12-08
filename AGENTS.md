# AGENTS.md

mlx-router is a local MLX server. Embeddings are the shipped mode. Completions come later, as a separate port.

## Invariants

- One process loads one snapshot. Do not keep a second model resident, and do not hot-swap architectures in-process.
- `--mode` accepts `embeddings` only. A completions port is a token loop and a KV cache behind the same `model_type` selection. Leave that out of the embedding path.
- The Qwen3 embedding scheme in `mlx_router.schemes` is the loader. `mlx-embeddings` is an optional oracle for `mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ`. It is GPL-3. Do not add call sites under `src`. Do not copy its source.
- The vector contract for Qwen3 is the one recorded in [issue #1](https://github.com/enotezz/mlx-router/issues/1). Last real token, then L2 norm. Do not invent a pooling or a normalization. Width is `hidden_size`.
- The queue stores one id row per job. Admission counts `len(ids)`, for a string and for caller-supplied ids. `--max-input-tokens` is the per-input cap (default 8192) on that length. Response `usage` counts those tokens. One forward is rows of one length bucket, at most 16 rows and 4096 padded positions (`rows × bucket`); the oldest row is included even when its bucket is wider. The budget compares safetensors size to `--max-memory-gb`. Loading a quantized snapshot must not allocate a float32 copy of a quantized matrix.
- Qwen3 attention uses MLX `mask="causal"`. Rows are right-padded to a bucket edge, and those edges include 320, 384, 448, 576, 640, 768, and 896. A packed row uses per-segment RoPE and a block-causal mask.
- Input past the context cap is `context_length_exceeded`, not HTTP 200 with a cut vector. Tokenization uses `truncation=False`.
- Keep the quantization stored in the checkpoint. Servable quantization is `bits` and `group_size` with mode omitted or `affine`. Any other mode exits before bind. Do not dequantize to change the vectors or the resident memory.
- Before bind, this process aborts if another process holds the instance lock, if the safetensors are larger than `--max-memory-gb`, or if the snapshot is unservable. Unservable means a missing scheme, a non-affine quantization, `rope_scaling` that is not null, sliding window, an input cap above `max_position_embeddings`, or a broken snapshot. Do not decide the open question of chat versus embedding Qwen3 checkpoints.
- `close()` drops the model and tokenizer and clears the MLX cache.
- Embedding responses keep input order.

The repository is MIT. See `LICENSE`. Do not replace it unless asked.

## Check

- `python -m pytest -m "not smoke and not oracle"`
- `ruff check .`
- `ruff format --check .`

`MLX_ROUTER_SMOKE=1 python -m pytest -m smoke -v --no-cov` talks to a server the operator already started. The suite does not launch that server.

`pip install -e ".[dev,oracle]"` then `MLX_ROUTER_ORACLE=1 python -m pytest -m oracle -v --no-cov` compares the scheme with `mlx-embeddings` 0.1.0 in float32.
