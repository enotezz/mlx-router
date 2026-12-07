import base64
import struct

import pytest

from mlx_router.prepare import PreparedRequest, RequestError, encode_embeddings, prepare_embeddings

MODEL = "m"
WIDTH = 4
VOCAB = 100
MAX_INPUT_TOKENS = 8
MAX_REQUEST_INPUTS = 4
MAX_REQUEST_TOKENS = 20


class _Tokenizer:
    def __init__(self, rows=None):
        self.calls: list[list[str]] = []
        self._rows = rows

    def __call__(self, texts: list[str]) -> list[list[int]]:
        self.calls.append(list(texts))
        if self._rows is not None:
            return self._rows
        return [[ord(text[0]), 99] for text in texts]


def _prepare(body, tokenize=None, **overrides):
    if tokenize is None:
        tokenize = _Tokenizer()
    kwargs = {
        "model_id": MODEL,
        "width": WIDTH,
        "vocab_size": VOCAB,
        "max_input_tokens": MAX_INPUT_TOKENS,
        "max_request_inputs": MAX_REQUEST_INPUTS,
        "max_request_tokens": MAX_REQUEST_TOKENS,
    }
    kwargs.update(overrides)
    return prepare_embeddings(body, tokenize=tokenize, **kwargs)


def _ok(body, tokenize=None, **overrides):
    result = _prepare(body, tokenize, **overrides)
    assert isinstance(result, PreparedRequest)
    return result


def _err(body, tokenize=None, **overrides):
    result = _prepare(body, tokenize, **overrides)
    assert isinstance(result, RequestError)
    assert result.type == "invalid_request_error"
    return result


def test_string_includes_the_appended_end_token_in_usage_only():
    tokenizer = _Tokenizer()
    prepared = _ok({"model": MODEL, "input": "ab"}, tokenizer)
    assert len(prepared.items) == 1
    assert prepared.items[0].ids[-1] == 99
    assert prepared.usage_tokens == len(prepared.items[0].ids)
    assert prepared.items[0].weight == len(prepared.items[0].ids)
    assert tokenizer.calls == [["ab"]]


def test_string_array_preserves_order():
    prepared = _ok({"model": MODEL, "input": ["ab", "cd"]})
    assert [item.ids for item in prepared.items] == [(ord("a"), 99), (ord("c"), 99)]


def test_flat_token_ids_are_one_embedding():
    tokenizer = _Tokenizer()
    prepared = _ok(
        {"model": MODEL, "input": list(range(10))},
        tokenizer,
        max_request_inputs=2,
        max_input_tokens=20,
    )
    assert len(prepared.items) == 1
    assert prepared.items[0].ids == tuple(range(10))
    assert prepared.items[0].weight == 10
    assert tokenizer.calls == []


def test_rows_of_token_ids():
    tokenizer = _Tokenizer()
    prepared = _ok({"model": MODEL, "input": [[1, 2], [3]]}, tokenizer)
    assert [item.ids for item in prepared.items] == [(1, 2), (3,)]
    assert tokenizer.calls == []


def test_whitespace_is_a_normal_string():
    tokenizer = _Tokenizer()
    prepared = _ok({"model": MODEL, "input": "  "}, tokenizer)
    assert isinstance(prepared, PreparedRequest)
    assert tokenizer.calls == [["  "]]


def test_user_field_is_ignored():
    prepared = _ok({"model": MODEL, "input": "ab", "user": "x"})
    assert isinstance(prepared, PreparedRequest)


def test_missing_model_is_404():
    error = _err({"input": "ab"})
    assert error.status == 404
    assert error.code == "model_not_found"
    assert error.param == "model"


def test_wrong_model_is_404():
    error = _err({"model": "other", "input": "ab"})
    assert error.status == 404
    assert error.code == "model_not_found"
    assert error.param == "model"


@pytest.mark.parametrize("raw", ["", [], [[]], ["ab", ""]])
def test_empty_string_empty_array_and_empty_row(raw):
    error = _err({"model": MODEL, "input": raw})
    assert error.status == 400
    assert error.code == "empty_input"
    assert error.param == "input"


@pytest.mark.parametrize("raw", [[1, "a"], [[[1]]], ["ab", 1]])
def test_mixed_and_deep_input_is_invalid(raw):
    error = _err({"model": MODEL, "input": raw})
    assert error.code == "invalid_input"
    assert error.param == "input"


@pytest.mark.parametrize("raw", [[1, True], [1, 1.0], [False]])
def test_bool_and_float_are_not_token_ids(raw):
    error = _err({"model": MODEL, "input": raw})
    assert error.code == "invalid_input"
    assert error.param == "input"


@pytest.mark.parametrize("dimensions", [True, 1.0, "2", 0, 5])
def test_bool_and_float_are_not_dimensions(dimensions):
    error = _err({"model": MODEL, "input": "ab", "dimensions": dimensions})
    assert error.code == "invalid_dimensions"
    assert error.param == "dimensions"


@pytest.mark.parametrize("raw", [[100], [-1]])
def test_id_outside_vocab(raw):
    error = _err({"model": MODEL, "input": raw})
    assert error.code == "invalid_input"
    assert error.param == "input"


def test_id_zero_is_in_vocab():
    prepared = _ok({"model": MODEL, "input": [0]})
    assert prepared.items[0].ids == (0,)


def test_tokenizer_output_is_not_checked_against_vocab():
    tokenizer = _Tokenizer(rows=[[1000]])
    prepared = _ok({"model": MODEL, "input": "ab"}, tokenizer, vocab_size=100)
    assert prepared.items[0].ids == (1000,)


def test_too_many_inputs_skips_tokenize():
    def explode(_texts):
        raise AssertionError("tokenize should not run")

    error = _err({"model": MODEL, "input": ["a"] * 5}, explode)
    assert error.code == "too_many_inputs"
    assert error.param == "input"


def test_short_ids_are_admitted_when_the_old_estimate_would_fail():
    tokenizer = _Tokenizer(rows=[[1]])
    prepared = _ok({"model": MODEL, "input": "a" * 40}, tokenizer, max_input_tokens=8)
    assert prepared.items[0].ids == (1,)
    assert prepared.items[0].weight == 1
    assert prepared.usage_tokens == 1


def test_real_length_over_cap_includes_the_end_token():
    tokenizer = _Tokenizer(rows=[[1] * 9])
    error = _err({"model": MODEL, "input": "ab"}, tokenizer, max_input_tokens=8)
    assert error.code == "context_length_exceeded"


def test_request_token_sum():
    tokenizer = _Tokenizer(rows=[[1] * 10, [1] * 11])
    error = _err(
        {"model": MODEL, "input": ["ab", "cd"]},
        tokenizer,
        max_input_tokens=21,
        max_request_tokens=20,
    )
    assert error.code == "too_many_tokens"
    assert error.param == "input"


@pytest.mark.parametrize("encoding_format", [None, "base16"])
def test_bad_encoding_format(encoding_format):
    error = _err({"model": MODEL, "input": "ab", "encoding_format": encoding_format})
    assert error.code == "invalid_encoding_format"
    assert error.param == "encoding_format"


def test_omitted_fields():
    prepared = _ok({"model": MODEL, "input": "ab"})
    assert prepared.dimensions is None
    assert prepared.encoding_format == "float"


def test_explicit_float_and_dimensions():
    prepared = _ok({"model": MODEL, "input": "ab", "encoding_format": "float", "dimensions": 2})
    assert prepared.encoding_format == "float"
    assert prepared.dimensions == 2


def test_full_width_is_not_renormalized():
    vectors = [[3.0, 4.0]]
    assert encode_embeddings(vectors, dimensions=None, encoding_format="float", width=2) == [
        [3.0, 4.0]
    ]
    assert encode_embeddings(vectors, dimensions=2, encoding_format="float", width=2) == [
        [3.0, 4.0]
    ]


def test_prefix_is_l2_normalized():
    encoded = encode_embeddings([[3.0, 4.0]], dimensions=1, encoding_format="float", width=2)
    assert encoded == [[1.0]]


def test_zero_prefix_stays_zero():
    encoded = encode_embeddings([[0.0, 5.0]], dimensions=1, encoding_format="float", width=2)
    assert encoded == [[0.0]]


def test_base64_is_little_endian_float32():
    encoded = encode_embeddings([[1.0, -2.0]], dimensions=None, encoding_format="base64", width=2)
    raw = base64.b64decode(encoded[0])
    assert raw == struct.pack("<ff", 1.0, -2.0)
