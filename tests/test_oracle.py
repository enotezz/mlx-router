import math
import os
from pathlib import Path

import mlx.core as mx
import pytest
from huggingface_hub import snapshot_download

from mlx_router.schemes.config import read_model_config
from mlx_router.schemes.qwen3 import Qwen3Scheme

REPO = "mlx-community/Qwen3-Embedding-0.6B-4bit-DWQ"
WIDTH = 1024
MIN_COSINE = 0.9999
TEXTS = [
    "hello",
    "Привет",
    "def f(n):\n    return n + 1\n",
]


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    return dot / (left_norm * right_norm)


def _rows(output: object) -> list[list[float]]:
    embeds = output.text_embeds
    if embeds.ndim == 1:
        embeds = embeds[None, :]
    return embeds.tolist()


@pytest.mark.oracle
def test_qwen3_matches_mlx_embeddings_on_the_dwq_snapshot():
    if os.environ.get("MLX_ROUTER_ORACLE") != "1":
        pytest.skip("set MLX_ROUTER_ORACLE=1 to compare against mlx-embeddings 0.1.0")
    import mlx_embeddings

    snapshot = Path(snapshot_download(repo_id=REPO))
    config = read_model_config(snapshot / "config.json")
    embedder = Qwen3Scheme().load(snapshot, config, max_length=2048, mx_module=mx)
    model, tokenizer = mlx_embeddings.load(str(snapshot))
    embedder._model.set_dtype(mx.float32)
    model.set_dtype(mx.float32)
    mx.eval(embedder._model.parameters(), model.parameters())
    embedder._forward = mx.compile(lambda ids, mask: embedder._model(ids, mask))

    def scheme_vectors(texts: list[str]) -> list[list[float]]:
        return embedder.embed(embedder.tokenize(texts))

    def oracle_vectors(texts: list[str]) -> list[list[float]]:
        generated = mlx_embeddings.generate(
            model, tokenizer, texts, max_length=2048, truncation=False
        )
        return _rows(generated)

    scheme_alone = [scheme_vectors([text])[0] for text in TEXTS]
    oracle_alone = [oracle_vectors([text])[0] for text in TEXTS]
    scheme_batch = scheme_vectors(TEXTS)
    oracle_batch = oracle_vectors(TEXTS)

    assert len(scheme_batch) == len(TEXTS)
    assert len(oracle_batch) == len(TEXTS)
    for index in range(len(TEXTS)):
        assert len(scheme_alone[index]) == WIDTH
        assert len(scheme_batch[index]) == WIDTH
        assert _cosine(scheme_alone[index], oracle_alone[index]) >= MIN_COSINE
        assert _cosine(scheme_batch[index], oracle_batch[index]) >= MIN_COSINE
        assert _cosine(scheme_alone[index], scheme_batch[index]) >= MIN_COSINE
        assert _cosine(oracle_alone[index], oracle_batch[index]) >= MIN_COSINE
