# Final fix report

## Ctrl-C stops the queue through uvicorn's handler

`serve` no longer installs `SIGINT` before `uvicorn.run`. That handler was replaced by `Server.capture_signals`, so accepted jobs kept embedding until the queue drained.

`EmbeddingServer` subclasses `uvicorn.Server` and overrides `handle_exit` to `stop.set()`, `queue.close()`, then the original `should_exit` behavior. `default_deps` runs that server. `serve` still unloads in `finally`: `stop.set()`, `queue.close()`, `worker.join()`, `embedder.close()`.

Covering test: `test_sigint_finishes_inflight_and_fails_the_waiter` (calls `EmbeddingServer.handle_exit` without binding a port).

Command:

```
uv run pytest tests/test_main.py tests/ --ignore=tests/test_smoke.py -q --tb=short
```

Output:

```
....................................                                     [100%]
36 passed in 0.25s
```
