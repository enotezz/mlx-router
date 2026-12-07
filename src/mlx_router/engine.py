from __future__ import annotations

import gc
from pathlib import Path

from mlx_router.limits import MAX_INPUT_TOKENS


class Embedder:
    def __init__(
        self,
        model: object,
        tokenizer: object,
        mlx_embeddings_module: object,
        mx_module: object,
        max_length: int = MAX_INPUT_TOKENS,
    ) -> None:
        self._model = model
        self._tokenizer = tokenizer
        self._mlx = mlx_embeddings_module
        self._mx = mx_module
        self.max_length = max_length

    def count_tokens(self, text: str) -> int:
        encoded = self._tokenizer(text, add_special_tokens=True, truncation=False)
        ids = encoded["input_ids"]
        if hasattr(ids, "shape"):
            return int(ids.shape[-1])
        return len(ids)

    def embed(self, texts: list[str]) -> list[list[float]]:
        outputs = self._mlx.generate(
            self._model,
            self._tokenizer,
            texts,
            max_length=self.max_length,
            truncation=False,
        )
        rows = outputs.text_embeds.tolist()
        if len(rows) != len(texts):
            raise RuntimeError(f"expected {len(texts)} embeddings, got {len(rows)}")
        return rows

    def close(self) -> None:
        self._model = None
        self._tokenizer = None
        self._mx.clear_cache()
        gc.collect()


def load_embedder(
    snapshot_dir: Path,
    mlx_embeddings_module: object,
    mx_module: object,
    max_length: int = MAX_INPUT_TOKENS,
) -> Embedder:
    model, tokenizer = mlx_embeddings_module.load(snapshot_dir)
    return Embedder(model, tokenizer, mlx_embeddings_module, mx_module, max_length)
