import json
import os
import urllib.request

import pytest

MODEL = "mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ"


@pytest.mark.smoke
def test_live_embedding_width():
    if os.environ.get("MLX_ROUTER_SMOKE") != "1":
        pytest.skip("set MLX_ROUTER_SMOKE=1 and start mlx-router yourself")
    body = json.dumps({"model": MODEL, "input": "hello"}).encode()
    request = urllib.request.Request(
        "http://127.0.0.1:8081/v1/embeddings",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = json.load(response)
    assert len(payload["data"][0]["embedding"]) == 1024
