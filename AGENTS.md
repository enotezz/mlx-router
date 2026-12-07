# AGENTS.md

mlx-router is a local MLX server. Embeddings are the shipped mode. Completions come later, as a separate port.

## Invariants

- One process loads one snapshot. Do not keep a second model resident, and do not hot-swap architectures in-process.
- `--mode` accepts `embeddings` only. A completions port is a token loop and a KV cache behind the same `model_type` selection. Leave that out of the embedding path.
- An embedding scheme is an adapter for one `model_type`. HTTP, the queue, and the memory budget see `embed` and the vector width.
- The vector contract for Qwen3 is the one recorded in [issue #1](https://github.com/enotezz/mlx-router/issues/1). Do not invent a pooling or a normalization.
- `mlx-embeddings` is the loader in this tree today. Issue #1 replaces it with an in-tree scheme and drops it from runtime dependencies. Do not add call sites. Do not copy its source. It is GPL-3. After the scheme exists it may stay as an optional oracle for `mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ`.
- Do not silently truncate. Input past the context cap is `context_length_exceeded`, not HTTP 200 with a cut vector.
- Keep the quantization stored in the checkpoint. Do not dequantize to change the vectors or the resident memory.
- An unknown scheme, an unknown quantization mode, or a broken snapshot exits at startup, before the process accepts requests.
- `close()` drops the model and tokenizer and clears the MLX cache.
- Embedding responses keep input order.

This repository has no `LICENSE` yet. Do not add one unless asked.

## Check

- `python -m pytest -m "not smoke"`
- `ruff check .`
- `ruff format --check .`

`MLX_ROUTER_SMOKE=1 python -m pytest -m smoke -v --no-cov` talks to a server the operator already started. The suite does not launch that server.
