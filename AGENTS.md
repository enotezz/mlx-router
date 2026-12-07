# AGENTS.md

mlx-router is a local MLX server. Embeddings are the shipped mode. Completions come later, as a separate port.

## Invariants

- One process loads one snapshot. Do not keep a second model resident, and do not hot-swap architectures in-process.
- `--mode` accepts `embeddings` only. A completions port is a token loop and a KV cache behind the same `model_type` selection. Leave that out of the embedding path.
- `mlx-embeddings` is the loader in this tree today. [Issue #1](https://github.com/enotezz/mlx-router/issues/1) replaces it with an in-tree scheme and drops it from runtime dependencies. Do not add call sites. Do not copy its source. It is GPL-3. After the scheme exists it may stay as an optional oracle for `mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ`.
- The vector contract for Qwen3 is the one recorded in [issue #1](https://github.com/enotezz/mlx-router/issues/1). Do not invent a pooling or a normalization.
- The issue #1 adapter boundary is the target, not this tree: HTTP, the queue, and the memory budget see `embed` and the vector width. Here the queue stores texts and a character estimate, `(len(text) + 3) // 4`. The budget compares safetensors size to `--max-memory-gb`.
- For the issue #1 scheme, do not silently truncate: input past the context cap is `context_length_exceeded`, not HTTP 200 with a cut vector. This tree only rejects a text when `estimate_tokens` (`(len(text) + 3) // 4`) is above 2048. `engine.py` calls `mlx_embeddings.generate(..., max_length=2048)` and does not pass `truncation=False`. `generate` defaults to `truncation=True`, so a string under that estimate can still be cut and returned as HTTP 200.
- Keep the quantization stored in the checkpoint. Do not dequantize to change the vectors or the resident memory.
- Before bind, this process aborts if another process holds the instance lock, if the safetensors are larger than `--max-memory-gb`, or if download or `mlx_embeddings.load` raises. There is no scheme registry and no quantization-mode read. Exiting on an unknown scheme, an unknown quantization mode, or a broken snapshot belongs to the in-tree scheme port in issue #1. Do not add a scheme or quant pre-check in front of the current loader. Do not decide issue #1's open question about chat versus embedding Qwen3 checkpoints.
- `close()` drops the model and tokenizer and clears the MLX cache.
- Embedding responses keep input order.

This repository has no `LICENSE` yet. Do not add one unless asked.

## Check

- `python -m pytest -m "not smoke"`
- `ruff check .`
- `ruff format --check .`

`MLX_ROUTER_SMOKE=1 python -m pytest -m smoke -v --no-cov` talks to a server the operator already started. The suite does not launch that server.
