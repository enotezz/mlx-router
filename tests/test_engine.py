from pathlib import Path

from mlx_router.engine import load_embedder


class _Embeds:
    def __init__(self, rows: list[list[float]]) -> None:
        self._rows = rows

    def tolist(self) -> list[list[float]]:
        return self._rows


class _Outputs:
    def __init__(self, rows: list[list[float]]) -> None:
        self.text_embeds = _Embeds(rows)


class _Mlx:
    def __init__(self) -> None:
        self.generate_calls: list[tuple] = []

    def load(self, snapshot_dir: object) -> tuple[str, str]:
        assert snapshot_dir == Path("/snapshots/model")
        return "model", "tokenizer"

    def generate(
        self,
        model: object,
        tokenizer: object,
        texts: list[str],
        max_length: int | None = None,
        truncation: bool = True,
    ) -> _Outputs:
        self.generate_calls.append((model, tokenizer, list(texts), max_length, truncation))
        return _Outputs([[1.0, 0.0], [0.0, 1.0]])


class _Mx:
    def __init__(self) -> None:
        self.clears = 0

    def clear_cache(self) -> None:
        self.clears += 1


def test_load_embedder_returns_rows_and_close_clears_cache(monkeypatch):
    collected: list[int] = []
    monkeypatch.setattr("mlx_router.engine.gc.collect", lambda: collected.append(1))
    mlx = _Mlx()
    mx = _Mx()
    embedder = load_embedder(Path("/snapshots/model"), mlx, mx)
    rows = embedder.embed(["alpha", "beta"])
    assert rows == [[1.0, 0.0], [0.0, 1.0]]
    assert mlx.generate_calls == [("model", "tokenizer", ["alpha", "beta"], 2048, False)]
    embedder.close()
    assert mx.clears == 1
    assert collected == [1]


class RecordingTokenizer:
    def __init__(self, encoded: dict) -> None:
        self._encoded = encoded
        self.calls: list[dict] = []

    def __call__(self, text: str, **kwargs: object) -> dict:
        self.calls.append(kwargs)
        return self._encoded


def test_count_tokens_uses_the_tokenizer_without_truncation():
    mlx = _Mlx()
    embedder = load_embedder(Path("/snapshots/model"), mlx, _Mx(), max_length=2048)
    embedder._tokenizer = RecordingTokenizer({"input_ids": [0, 1, 2]})
    assert embedder.count_tokens("hi") == 3
    assert embedder._tokenizer.calls[-1]["truncation"] is False


def test_count_tokens_reads_the_last_axis_when_ids_have_shape():
    class _Ids:
        shape = (2, 5)

    mlx = _Mlx()
    embedder = load_embedder(Path("/snapshots/model"), mlx, _Mx(), max_length=2048)
    embedder._tokenizer = RecordingTokenizer({"input_ids": _Ids()})
    assert embedder.count_tokens("hi") == 5


def test_cache_limit_lives_in_limits():
    from mlx_router.budget import CACHE_LIMIT_BYTES
    from mlx_router.limits import CACHE_LIMIT_BYTES as LIMITED

    assert CACHE_LIMIT_BYTES is LIMITED
    assert CACHE_LIMIT_BYTES == 256 * 1024 * 1024
