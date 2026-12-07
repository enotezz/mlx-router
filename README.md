# mlx-router

Experimental local embeddings server for Apple Silicon. One process loads one MLX model and serves OpenAI `POST /v1/embeddings` on `127.0.0.1`.

```bash
mlx-router --mode embeddings \
  --model mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ \
  --max-memory-gb 4 \
  --ttl 30 \
  --port 8081
```

When the in-memory queue is full, the server answers busy and does not keep the request body.

A request that waits longer than `--ttl` is dropped with an error and is not embedded; a batch the worker has already started still finishes, and the model stays loaded until the process exits.

Point SocratiCode at this server with:

```bash
EMBEDDING_PROVIDER=lmstudio
EMBEDDING_MODEL=mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ
EMBEDDING_DIMENSIONS=1024
LMSTUDIO_URL=http://127.0.0.1:8081/v1
```

The live width check does not start the server. Start the command above, then run `MLX_ROUTER_SMOKE=1 python -m pytest -m smoke -v --no-cov`. Without that variable the smoke test is skipped. `python -m pytest -m "not smoke"` runs the rest of the suite and prints branch coverage for `mlx_router`. `ruff check .` and `ruff format --check .` are the lint and format checks. Dev tools install with `pip install -e ".[dev]"`.
