# mlx-router

Local MLX server for Apple Silicon. One process loads one model and serves an OpenAI-compatible HTTP API on `127.0.0.1`.

Embeddings are available. Completions are the next mode.

## Run

`mlx-router` is on `PATH` only after install. That install is also what [Develop](#develop) uses:

```bash
pip install -e ".[dev]"
```

`qwen3` loads from this checkout when the `mlx_router.embedding_schemes` entry-point group is missing. `pip install -e ".[dev]"` is what puts `mlx-router` on `PATH`.

```bash
mlx-router --mode embeddings \
  --model mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ \
  --max-memory-gb 16 \
  --max-input-tokens 8192 \
  --max-queue-tokens 32768 \
  --ttl 30 \
  --port 8081
```

`--max-input-tokens` is the per-input cap (default 8192). `--max-queue-tokens` defaults to 32768. `--max-memory-gb` defaults to 16. `--max-request-inputs` defaults to 2048. `--max-request-tokens` defaults to 300000. Each flag must be at least 1. One forward is rows of one length bucket, at most 32 rows and 16384 padded positions; the oldest row runs alone when its bucket is wider. Qwen3 attention uses `mask="causal"`. Rows are right-padded, and from 128 through 640 the bucket edges step by 32, and from 704 through 2048 they step by 64.

The process binds to `127.0.0.1`. `--cache-dir` defaults to `~/.cache/huggingface`, which is this process's cache root: repos are stored directly under that directory, not under `~/.cache/huggingface/hub`. Reusing an existing hub cache means `--cache-dir ~/.cache/huggingface/hub`. A second process exits instead of loading another snapshot.

The SocratiCode input driver is off unless both `--driver socraticode` and `--query-task` are set. When enabled, queries become `Instruct: {sentence}\nQuery:{text}` and documents lose only the `search_document: ` prefix. A collection built without the driver does not match queries served with it.

## API

`GET /v1/models` returns the loaded model. Each model has `created` (unix second when the snapshot finished loading) and `owned_by` (`mlx-router`).

`POST /v1/embeddings` takes a JSON body. `model` must be the snapshot this process loaded. `input` is one of four forms: a string, an array of strings, an array of token ids, or an array of arrays of token ids. `dimensions` shortens the vector and L2-normalizes the prefix. `dimensions` equal to width is the embedder's list with no second L2. `encoding_format` is `float` or `base64`; omitted is `float`. `user` is ignored.

`usage.prompt_tokens` and `usage.total_tokens` count tokens actually embedded, including the end token on strings. Caller-supplied id rows are not tokenized and do not grow an end token.

Every error object includes `param` (JSON `null` when no single field is at fault). A full queue is 429 `rate_limit_error` / `rate_limit_exceeded` and does not keep the request body. A body over 4 MiB is 400 `request_too_large`. A request that waits longer than `--ttl` is dropped with 408 (a local extension) and is not embedded. A batch the worker has already started still finishes. The model stays loaded until the process exits.

## Clients

```bash
curl http://127.0.0.1:8081/v1/embeddings \
  -H 'content-type: application/json' \
  -d '{"model":"mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ","input":"hello"}'
```

Point SocratiCode at this server with:

```bash
EMBEDDING_PROVIDER=lmstudio
EMBEDDING_MODEL=mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ
EMBEDDING_DIMENSIONS=1024
LMSTUDIO_URL=http://127.0.0.1:8081/v1
```

## Develop

Install is the command in [Run](#run).

`python -m pytest -m "not smoke and not oracle"` runs the suite and prints branch coverage for `mlx_router`. `ruff check .` and `ruff format --check .` are the lint and format checks.

The smoke test does not start the server. Start the command in [Run](#run), then run `MLX_ROUTER_SMOKE=1 python -m pytest -m smoke -v --no-cov`. Without that variable the smoke test is skipped.

The oracle extra is `pip install -e ".[dev,oracle]"` and it pulls GPL-3; the base install does not. The oracle command is `MLX_ROUTER_ORACLE=1 python -m pytest -m oracle -v --no-cov`.

## Next

Completions are a second port: a token loop and a KV cache, selected by `model_type`, in the same one-process server.
