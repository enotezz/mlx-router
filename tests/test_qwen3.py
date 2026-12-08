import math

import pytest

from mlx_router.errors import InputTooLong
from mlx_router.schemes.config import ModelArgs
from mlx_router.schemes.qwen3 import Qwen3Embedder, Qwen3Model


class _RecordingTokenizer:
    def __init__(self) -> None:
        self.kwargs = None

    def __call__(self, texts, **kwargs):
        self.kwargs = kwargs
        assert texts == ["hi"]
        return {"input_ids": [[4, 5]]}


def test_tokenize_returns_the_tokenizer_rows():
    tokenizer = _RecordingTokenizer()
    embedder = Qwen3Embedder(object(), tokenizer, object(), width=4, max_length=8, vocab_size=128)
    assert embedder.tokenize(["hi"]) == [[4, 5]]
    assert tokenizer.kwargs["add_special_tokens"] is True
    assert tokenizer.kwargs["padding"] is False
    assert tokenizer.kwargs["truncation"] is False


class _ExplodingModel:
    def __call__(self, *args, **kwargs):
        raise AssertionError("model must not be called")


def test_embed_rejects_overlong_ids():
    embedder = Qwen3Embedder(
        _ExplodingModel(), object(), object(), width=4, max_length=2, vocab_size=128
    )
    with pytest.raises(InputTooLong):
        embedder.embed([[1, 2, 3]])


def test_bucket_length_rounds_up_and_stops_at_max_length():
    from mlx_router.schemes.qwen3 import bucket_length

    assert bucket_length(1, 2048) == 32
    assert bucket_length(32, 2048) == 32
    assert bucket_length(33, 2048) == 64
    assert bucket_length(2048, 2048) == 2048
    assert bucket_length(40, 100) == 64
    assert bucket_length(80, 100) == 100
    assert bucket_length(10, 16) == 16
    assert bucket_length(2048, 32768) == 2048
    assert bucket_length(2049, 32768) == 4096
    assert bucket_length(4096, 32768) == 4096
    assert bucket_length(4097, 32768) == 8192
    assert bucket_length(30000, 32768) == 32768
    assert bucket_length(2049, 3000) == 3000
    assert bucket_length(257, 2048) == 288
    assert bucket_length(320, 2048) == 320
    assert bucket_length(321, 2048) == 352
    assert bucket_length(384, 2048) == 384
    assert bucket_length(129, 2048) == 160
    assert bucket_length(193, 2048) == 224
    assert bucket_length(385, 2048) == 416
    assert bucket_length(448, 2048) == 448
    assert bucket_length(449, 2048) == 480
    assert bucket_length(512, 2048) == 512
    assert bucket_length(513, 2048) == 544
    assert bucket_length(576, 2048) == 576
    assert bucket_length(577, 2048) == 608
    assert bucket_length(641, 2048) == 704
    assert bucket_length(769, 2048) == 832
    assert bucket_length(897, 2048) == 960
    assert bucket_length(1025, 2048) == 1088
    assert bucket_length(1985, 2048) == 2048
    assert bucket_length(257, 300) == 288
    assert bucket_length(289, 300) == 300
    assert bucket_length(300, 300) == 300


def test_bucket_edges_follow_the_32_and_64_steps():
    from mlx_router.buckets import _BUCKET_EDGES

    edges = _BUCKET_EDGES
    assert edges[:2] == (32, 64)
    assert 96 not in edges
    assert 672 not in edges
    fine = [edge for edge in edges if 128 <= edge <= 640]
    wide = [edge for edge in edges if 704 <= edge <= 2048]
    assert fine[0] == 128 and fine[-1] == 640
    assert all(fine[index + 1] - fine[index] == 32 for index in range(len(fine) - 1))
    assert wide[0] == 704 and wide[-1] == 2048
    assert all(wide[index + 1] - wide[index] == 64 for index in range(len(wide) - 1))
    assert edges == (32, 64, *fine, *wide)


def test_embed_right_pads_to_the_bucket():
    import mlx.core as mx

    class _Spy:
        def __call__(self, ids):
            self.ids = ids
            batch, length = ids.shape
            return mx.zeros((batch, length, 4))

    spy = _Spy()
    embedder = Qwen3Embedder(spy, _PadTokenizer(), mx, width=4, max_length=2048, vocab_size=128)
    row = list(range(1, 41))
    embedder.embed([row])
    assert tuple(spy.ids.shape) == (1, 64)
    assert spy.ids[0, :40].tolist() == row
    assert spy.ids[0, 40:].tolist() == [0] * 24


def test_embed_right_pads_a_300_id_row_to_320():
    import mlx.core as mx

    class _Spy:
        def __call__(self, ids):
            self.ids = ids
            batch, length = ids.shape
            return mx.zeros((batch, length, 4))

    spy = _Spy()
    embedder = Qwen3Embedder(spy, _PadTokenizer(), mx, width=4, max_length=2048, vocab_size=128)
    row = [1] * 300
    embedder.embed([row])
    assert tuple(spy.ids.shape) == (1, 320)
    assert spy.ids[0, :300].tolist() == row
    assert spy.ids[0, 300:].tolist() == [0] * 20


def test_load_evaluates_parameters_before_compile(tmp_path, monkeypatch):
    import mlx.core as mx

    from mlx_router.schemes.config import ModelConfig
    from mlx_router.schemes.qwen3 import Qwen3Scheme

    snapshot = _save_snapshot(tmp_path, _float_weights())
    order = []
    compile_kwargs = []

    class _Mx:
        def load(self, path):
            return mx.load(path)

        def eval(self, *args, **kwargs):
            order.append(("eval",))
            return mx.eval(*args, **kwargs)

        def compile(self, function, *args, **kwargs):
            order.append(("compile",))
            compile_kwargs.append(kwargs)
            return mx.compile(function, *args, **kwargs)

    class _Tokenizer:
        pad_token_id = 0
        padding_side = "left"

    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: _Tokenizer(),
    )
    config = ModelConfig(
        model_type="qwen3",
        args=_small_args(),
        quant_bits=None,
        quant_group_size=None,
        use_sliding_window=False,
    )
    embedder = Qwen3Scheme().load(snapshot, config, max_length=64, mx_module=_Mx())
    assert order == [("eval",), ("compile",)]
    assert embedder.vocab_size == config.args.vocab_size
    assert all(kwargs.get("shapeless") is not True for kwargs in compile_kwargs)


def test_compiled_bucket_matches_eager_forward():
    import mlx.core as mx

    model = Qwen3Model(_small_args())
    mx.eval(model.parameters())

    class _Unused:
        def __call__(self, *args, **kwargs):
            raise AssertionError("embed must call _forward")

    embedder = Qwen3Embedder(
        _Unused(), _PadTokenizer(), mx, width=32, max_length=64, vocab_size=128
    )
    embedder._forward = mx.compile(lambda ids: model(ids))

    def eager_vector(ids: list[int]) -> list[float]:
        hidden = model(mx.array([ids]))
        pooled = hidden[0, len(ids) - 1]
        pooled = pooled / mx.sqrt(mx.sum(pooled * pooled))
        mx.eval(pooled)
        return pooled.tolist()

    short = [1, 2, 3]
    long = list(range(1, 41))
    assert _cosine(embedder.embed([short])[0], eager_vector(short)) >= 0.9999
    assert _cosine(embedder.embed([long])[0], eager_vector(long)) >= 0.9999


def _cosine(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    return dot / (left_norm * right_norm)


def _l2(row: list[float]) -> float:
    return math.sqrt(sum(value * value for value in row))


class _PadTokenizer:
    pad_token_id = 0


def test_right_pad_matches_the_unpadded_row():
    import mlx.core as mx

    args = ModelArgs(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        vocab_size=32,
        max_position_embeddings=64,
    )
    model = Qwen3Model(args)
    embedder = Qwen3Embedder(model, _PadTokenizer(), mx, width=32, max_length=64, vocab_size=128)
    short = [1, 2, 3]
    long = [4, 5, 6, 7, 8]
    alone = embedder.embed([short])[0]
    batched = embedder.embed([short, long])
    long_alone = embedder.embed([long])[0]
    assert _cosine(batched[0], alone) >= 0.9999
    assert _cosine(batched[1], long_alone) >= 0.9999
    assert abs(_l2(alone) - 1) < 1e-4
    assert abs(_l2(batched[0]) - 1) < 1e-4
    assert abs(_l2(batched[1]) - 1) < 1e-4
    assert abs(_l2(long_alone) - 1) < 1e-4


def test_packed_segments_match_separate_rows_and_a_solo_row_stays_causal():
    import mlx.core as mx

    from mlx_router.pack import align64

    args = ModelArgs(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        vocab_size=32,
        max_position_embeddings=64,
    )
    model = Qwen3Model(args)
    embedder = Qwen3Embedder(model, _PadTokenizer(), mx, width=32, max_length=64, vocab_size=128)
    packed = [1, 2, 3, 4, 5, 6]
    width = align64(len(packed), embedder.max_length)
    padded = packed + [0] * (width - len(packed))
    hidden = model(mx.array([padded]), ends=[3, 6])
    left = _normalize_hidden(hidden, 2)
    right = _normalize_hidden(hidden, 5)
    assert _cosine(left, embedder.embed([[1, 2, 3]])[0]) >= 0.9999
    assert _cosine(right, embedder.embed([[4, 5, 6]])[0]) >= 0.9999

    solo = [1, 2, 3]
    solo_width = align64(len(solo), embedder.max_length)
    solo_padded = solo + [0] * (solo_width - len(solo))
    solo_hidden = model(mx.array([solo_padded]), ends=[len(solo)])
    unpadded = model(mx.array([solo]))
    packed_solo = _normalize_hidden(solo_hidden, len(solo) - 1)
    causal_solo = _normalize_hidden(unpadded, len(solo) - 1)
    assert _cosine(packed_solo, causal_solo) >= 0.9999


def test_packed_batches_group_by_padded_width(monkeypatch):
    import mlx.core as mx

    from mlx_router.schemes import qwen3

    monkeypatch.setattr(qwen3, "PACK_ENABLED", True)
    args = ModelArgs(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        vocab_size=32,
        max_position_embeddings=128,
    )
    model = Qwen3Model(args)
    embedder = Qwen3Embedder(model, _PadTokenizer(), mx, width=32, max_length=128, vocab_size=32)
    calls: list[tuple[tuple[int, ...], object]] = []

    def spy(ids, ends=None):
        calls.append((tuple(ids.shape), ends))
        return model(ids, ends)

    embedder._forward = spy
    rows = [
        [1] * 40,
        [2] * 40,
        [3] * 40,
        [4] * 40,
        [5] * 25,
        [6] * 33,
        [7] * 7,
        [8] * 33,
    ]
    vectors = embedder.embed(rows)
    assert calls == [
        ((4, 64), None),
        ((2, 64), [[25, 58], [7, 40]]),
    ]
    for row, vector in zip(rows[:4], vectors[:4], strict=True):
        assert _cosine(vector, _causal_vector(model, row)) >= 0.9999
    assert _cosine(vectors[4], _segment_vector(model, rows[4] + rows[5], [25, 58], 0)) >= 0.9999
    assert _cosine(vectors[5], _segment_vector(model, rows[4] + rows[5], [25, 58], 1)) >= 0.9999
    assert _cosine(vectors[6], _segment_vector(model, rows[6] + rows[7], [7, 40], 0)) >= 0.9999
    assert _cosine(vectors[7], _segment_vector(model, rows[6] + rows[7], [7, 40], 1)) >= 0.9999

    calls.clear()
    paired = [[1] * 25, [2] * 33, [3] * 25, [4] * 33]
    paired_vectors = embedder.embed(paired)
    assert calls == [((2, 64), [25, 58])]
    for left, right in ((0, 1), (2, 3)):
        ids = paired[left] + paired[right]
        assert _cosine(paired_vectors[left], _segment_vector(model, ids, [25, 58], 0)) >= 0.9999
        assert _cosine(paired_vectors[right], _segment_vector(model, ids, [25, 58], 1)) >= 0.9999


def _causal_vector(model, ids: list[int]) -> list[float]:
    import mlx.core as mx

    hidden = model(mx.array([ids]))
    return _normalize_hidden(hidden, len(ids) - 1)


def _segment_vector(model, ids: list[int], ends: list[int], segment: int) -> list[float]:
    import mlx.core as mx

    from mlx_router.pack import align64

    padded = ids + [0] * (align64(len(ids), 128) - len(ids))
    hidden = model(mx.array([padded]), ends=ends)
    return _normalize_hidden(hidden, ends[segment] - 1)


def _normalize_hidden(hidden, index: int) -> list[float]:
    import mlx.core as mx

    pooled = hidden[0, index]
    pooled = pooled / mx.sqrt(mx.sum(pooled * pooled))
    mx.eval(pooled)
    return pooled.tolist()


def test_right_pad_matches_across_the_new_buckets():
    import mlx.core as mx

    args = ModelArgs(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        vocab_size=32,
        max_position_embeddings=512,
    )
    model = Qwen3Model(args)

    def unpadded(ids: list[int]) -> list[float]:
        hidden = model(mx.array([ids]))
        pooled = hidden[0, len(ids) - 1]
        pooled = pooled / mx.sqrt(mx.sum(pooled * pooled))
        mx.eval(pooled)
        return pooled.tolist()

    def check(rows: list[list[int]], tokenizer: object) -> None:
        embedder = Qwen3Embedder(model, tokenizer, mx, width=32, max_length=512, vocab_size=32)
        vectors = embedder.embed(rows)
        for row, vector in zip(rows, vectors, strict=True):
            assert _cosine(vector, unpadded(row)) >= 0.9999
            assert abs(_l2(vector) - 1) < 1e-4

    check([[1] * 300, [1] * 320], _PadTokenizer())
    check([[1] * 449], _PadTokenizer())
    check([[1] * 449, [1] * 500], _PadTokenizer())

    class _PadSeven:
        pad_token_id = 7

    check([[1] * 40], _PadSeven())


def _small_args() -> ModelArgs:
    return ModelArgs(
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        vocab_size=32,
        max_position_embeddings=64,
    )


def test_prepare_tokenizer_requires_pad_token_id():
    from mlx_router.schemes.qwen3 import prepare_tokenizer

    class _Tokenizer:
        padding_side = "left"
        pad_token_id = 151643

    tokenizer = prepare_tokenizer(_Tokenizer())
    assert tokenizer.padding_side == "left"

    class _MissingPad:
        padding_side = "left"
        pad_token_id = None

    with pytest.raises(RuntimeError):
        prepare_tokenizer(_MissingPad())


def _save_snapshot(tmp_path, weights: dict):
    import mlx.core as mx

    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    mx.save_safetensors(str(snapshot / "model.safetensors"), weights)
    return snapshot


def _float_weights():
    import mlx.core as mx
    import mlx.utils as mx_utils

    model = Qwen3Model(_small_args())
    weights = dict(mx_utils.tree_flatten(model.parameters()))
    weights["lm_head.weight"] = mx.zeros((32, 32))
    return weights


def test_load_drops_lm_head(tmp_path, monkeypatch):
    import mlx.core as mx
    import mlx.utils as mx_utils

    from mlx_router.schemes.config import ModelConfig
    from mlx_router.schemes.qwen3 import Qwen3Scheme

    snapshot = _save_snapshot(tmp_path, _float_weights())

    class _Tokenizer:
        pad_token_id = 0
        padding_side = "left"

    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: _Tokenizer(),
    )
    config = ModelConfig(
        model_type="qwen3",
        args=_small_args(),
        quant_bits=None,
        quant_group_size=None,
        use_sliding_window=False,
    )
    embedder = Qwen3Scheme().load(snapshot, config, max_length=64, mx_module=mx)
    assert embedder.width == 32
    assert embedder._tokenizer.padding_side == "left"
    names = [name for name, _ in mx_utils.tree_flatten(embedder._model.parameters())]
    assert names
    assert not any(name.startswith("lm_head") for name in names)


def _refuse(*_args, **_kwargs):
    raise AssertionError


def _quantized_snapshot(tmp_path):
    import mlx.nn as nn
    import mlx.utils as mx_utils

    source = Qwen3Model(_small_args())
    nn.quantize(source, bits=4, group_size=32)
    return _save_snapshot(tmp_path, dict(mx_utils.tree_flatten(source.parameters())))


def _patch_tokenizer(monkeypatch):
    class _Tokenizer:
        pad_token_id = 0
        padding_side = "left"

    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: _Tokenizer(),
    )


def test_load_builds_quantized_parameters_before_load_weights(tmp_path, monkeypatch):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.utils as mx_utils

    from mlx_router.schemes.config import ModelConfig
    from mlx_router.schemes.qwen3 import Qwen3Scheme

    snapshot = _quantized_snapshot(tmp_path)
    order = []
    real_load_weights = nn.Module.load_weights

    def load_weights(self, file_or_weights, strict=True):
        names = [name for name, _ in mx_utils.tree_flatten(self.parameters())]
        assert "embed_tokens.scales" in names
        order.append("load_weights")
        return real_load_weights(self, file_or_weights, strict=strict)

    monkeypatch.setattr(nn, "quantize", _refuse)
    monkeypatch.setattr(nn, "Linear", _refuse)
    monkeypatch.setattr(nn, "Embedding", _refuse)
    monkeypatch.setattr(nn.QuantizedLinear, "__init__", _refuse)
    monkeypatch.setattr(nn.QuantizedEmbedding, "__init__", _refuse)
    monkeypatch.setattr(nn.Module, "load_weights", load_weights)
    _patch_tokenizer(monkeypatch)
    config = ModelConfig(
        model_type="qwen3",
        args=_small_args(),
        quant_bits=4,
        quant_group_size=32,
        use_sliding_window=False,
    )
    Qwen3Scheme().load(snapshot, config, max_length=64, mx_module=mx)
    assert order == ["load_weights"]
    assert nn.quantize is _refuse


def test_prefill_dequant_matches_quantized_matmul_and_short_rows_skip_it():
    import mlx.core as mx
    import mlx.nn as nn

    from mlx_router.schemes import qwen3

    # K and N match a Qwen3 key projection. At 1024 tokens the prefill path
    # matches quantized_matmul exactly; a smaller toy shape does not.
    linear = nn.Linear(2560, 1024, bias=False)
    linear.weight = mx.random.normal(linear.weight.shape, dtype=mx.bfloat16)
    quantized = nn.QuantizedLinear.from_linear(linear, group_size=64, bits=4)
    wide = mx.random.normal((4, 256, 2560), dtype=mx.bfloat16)
    got = qwen3.apply_linear(quantized, wide)
    expect = quantized(wide)
    mx.eval(got, expect)
    assert mx.max(mx.abs(got - expect)).item() == 0.0

    calls: list[int] = []
    real = mx.dequantize

    def spy(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    short = mx.random.normal((1, 32, 2560), dtype=mx.bfloat16)
    original = qwen3.mx.dequantize
    qwen3.mx.dequantize = spy
    try:
        out = qwen3.apply_linear(quantized, short)
        mx.eval(out)
    finally:
        qwen3.mx.dequantize = original
    assert calls == []


def test_partial_quant_keeps_a_float_embedding(tmp_path, monkeypatch):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.utils as mx_utils

    from mlx_router.schemes.config import ModelConfig
    from mlx_router.schemes.qwen3 import Qwen3Scheme

    source = Qwen3Model(_small_args())
    nn.quantize(source, bits=4, group_size=32)
    weights = dict(mx_utils.tree_flatten(source.parameters()))
    del weights["embed_tokens.scales"]
    del weights["embed_tokens.biases"]
    weights["embed_tokens.weight"] = mx.zeros((32, 32))
    snapshot = _save_snapshot(tmp_path, weights)
    _patch_tokenizer(monkeypatch)
    config = ModelConfig(
        model_type="qwen3",
        args=_small_args(),
        quant_bits=4,
        quant_group_size=32,
        use_sliding_window=False,
    )
    embedder = Qwen3Scheme().load(snapshot, config, max_length=64, mx_module=mx)
    assert type(embedder._model.embed_tokens) is nn.Embedding
    assert type(embedder._model.layers[0].self_attn.q_proj) is nn.QuantizedLinear


def test_load_strips_model_prefix(tmp_path, monkeypatch):
    import mlx.core as mx
    import mlx.nn as nn
    import mlx.utils as mx_utils

    from mlx_router.schemes.config import ModelConfig
    from mlx_router.schemes.qwen3 import Qwen3Scheme

    source = Qwen3Model(_small_args())
    nn.quantize(source, bits=4, group_size=32)
    saved = dict(mx_utils.tree_flatten(source.parameters()))
    weights = {f"model.{key}": value for key, value in saved.items()}
    weights["lm_head.weight"] = mx.zeros((32, 32))
    weights["model.lm_head.weight"] = mx.zeros((32, 32))
    snapshot = _save_snapshot(tmp_path, weights)

    class _Tokenizer:
        pad_token_id = 0
        padding_side = "left"

    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: _Tokenizer(),
    )
    config = ModelConfig(
        model_type="qwen3",
        args=_small_args(),
        quant_bits=4,
        quant_group_size=32,
        use_sliding_window=False,
    )
    embedder = Qwen3Scheme().load(snapshot, config, max_length=64, mx_module=mx)
    loaded = dict(mx_utils.tree_flatten(embedder._model.parameters()))
    names = list(loaded)
    assert "embed_tokens.weight" in names
    assert "embed_tokens.scales" in names
    assert "embed_tokens.biases" in names
    assert not any(name.startswith("lm_head") or name.startswith("model.") for name in names)
    assert mx.array_equal(loaded["embed_tokens.weight"], saved["embed_tokens.weight"]).item()


def test_load_embedder_loads_a_prefixed_snapshot(tmp_path, monkeypatch):
    import json

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.utils as mx_utils

    from mlx_router.schemes.load import load_embedder
    from mlx_router.schemes.qwen3 import Qwen3Scheme

    args = _small_args()
    source = Qwen3Model(args)
    nn.quantize(source, bits=4, group_size=32)
    saved = dict(mx_utils.tree_flatten(source.parameters()))
    weights = {f"model.{key}": value for key, value in saved.items()}
    weights["lm_head.weight"] = mx.zeros((args.vocab_size, args.hidden_size))
    snapshot = _save_snapshot(tmp_path, weights)
    snapshot.joinpath("config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3",
                "hidden_size": args.hidden_size,
                "num_hidden_layers": args.num_hidden_layers,
                "num_attention_heads": args.num_attention_heads,
                "num_key_value_heads": args.num_key_value_heads,
                "head_dim": args.head_dim,
                "intermediate_size": args.intermediate_size,
                "rms_norm_eps": args.rms_norm_eps,
                "rope_theta": args.rope_theta,
                "vocab_size": args.vocab_size,
                "max_position_embeddings": args.max_position_embeddings,
                "quantization": {"bits": 4, "group_size": 32},
            }
        )
    )

    class _Tokenizer:
        pad_token_id = 0
        padding_side = "left"

    monkeypatch.setattr(
        "transformers.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: _Tokenizer(),
    )
    embedder = load_embedder(
        snapshot,
        max_length=64,
        mx_module=mx,
        entries=[("qwen3", Qwen3Scheme)],
    )
    loaded = dict(mx_utils.tree_flatten(embedder._model.parameters()))
    assert embedder.width == args.hidden_size
    assert mx.array_equal(loaded["embed_tokens.weight"], saved["embed_tokens.weight"]).item()


def test_close_drops_the_module_and_clears_cache(monkeypatch):
    calls = []

    class _Mx:
        def clear_cache(self) -> None:
            calls.append("clear_cache")

    monkeypatch.setattr(
        "mlx_router.schemes.qwen3.gc.collect",
        lambda: calls.append("gc.collect"),
    )
    embedder = Qwen3Embedder(object(), object(), _Mx(), width=4, max_length=8, vocab_size=128)
    embedder.close()
    assert calls == ["clear_cache", "gc.collect"]
