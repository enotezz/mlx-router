import base64
import math
import struct
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class PreparedInput:
    ids: tuple[int, ...]
    weight: int


@dataclass(frozen=True)
class PreparedRequest:
    items: tuple[PreparedInput, ...]
    usage_tokens: int
    dimensions: int | None
    encoding_format: str  # "float" or "base64"


@dataclass(frozen=True)
class RequestError:
    message: str
    type: str
    code: str
    param: str | None
    status: int


def prepare_embeddings(
    body: dict,
    *,
    model_id: str,
    width: int,
    vocab_size: int,
    max_input_tokens: int,
    max_request_inputs: int,
    max_request_tokens: int,
    tokenize: Callable[[list[str]], list[list[int]]],
) -> PreparedRequest | RequestError:
    from mlx_router.queue import estimate_tokens

    if body.get("model") != model_id:
        return _error("model not found", "model_not_found", "model", 404)

    classified = _classify_input(body.get("input") if "input" in body else _MISSING)
    if isinstance(classified, RequestError):
        return classified
    kind, texts, rows = classified

    encoding = _encoding_format(body)
    if isinstance(encoding, RequestError):
        return encoding
    dimensions = _dimensions(body, width)
    if isinstance(dimensions, RequestError):
        return dimensions

    count = 1 if kind in {"string", "flat_ids"} else len(rows if kind == "id_rows" else texts)
    if count > max_request_inputs:
        return _error("too many inputs", "too_many_inputs", "input", 400)

    if kind in {"string", "strings"}:
        raw_rows = tokenize(texts)
        built = [tuple(row) for row in raw_rows]
        weights = [estimate_tokens(text) for text in texts]
    else:
        for row in rows:
            if any(token < 0 or token >= vocab_size for token in row):
                return _error("invalid input", "invalid_input", "input", 400)
        built = [tuple(row) for row in rows]
        weights = [len(row) for row in built]

    if any(len(row) > max_input_tokens for row in built):
        return _error("context length exceeded", "context_length_exceeded", "input", 400)
    if kind in {"string", "strings"} and any(weight > max_input_tokens for weight in weights):
        return _error("context length exceeded", "context_length_exceeded", "input", 400)

    usage = sum(len(row) for row in built)
    if usage > max_request_tokens:
        return _error("too many tokens", "too_many_tokens", "input", 400)

    items = tuple(
        PreparedInput(ids=row, weight=weight) for row, weight in zip(built, weights, strict=True)
    )
    return PreparedRequest(
        items=items,
        usage_tokens=usage,
        dimensions=dimensions,
        encoding_format=encoding,
    )


def encode_embeddings(
    vectors: list[list[float]],
    *,
    dimensions: int | None,
    encoding_format: str,
    width: int,
) -> list[list[float] | str]:
    encoded: list[list[float] | str] = []
    for vector in vectors:
        if dimensions is None or dimensions == width:
            values = vector
        else:
            values = _normalize_prefix(vector[:dimensions])
        if encoding_format == "base64":
            raw = struct.pack(f"<{len(values)}f", *values)
            encoded.append(base64.b64encode(raw).decode("ascii"))
        else:
            encoded.append(values)
    return encoded


class _Missing:
    pass


_MISSING = _Missing()


def _error(message: str, code: str, param: str | None, status: int) -> RequestError:
    return RequestError(message, "invalid_request_error", code, param, status)


def _is_token(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _classify_input(raw: object):
    if isinstance(raw, str):
        if raw == "":
            return _error("empty input", "empty_input", "input", 400)
        return "string", [raw], []
    if isinstance(raw, list):
        if not raw:
            return _error("empty input", "empty_input", "input", 400)
        if all(isinstance(item, str) for item in raw):
            if any(item == "" for item in raw):
                return _error("empty input", "empty_input", "input", 400)
            return "strings", list(raw), []
        if all(_is_token(item) for item in raw):
            return "flat_ids", [], [raw]
        if all(isinstance(item, list) for item in raw):
            rows: list[list[int]] = []
            for item in raw:
                if not item:
                    return _error("empty input", "empty_input", "input", 400)
                if not all(_is_token(token) for token in item):
                    return _error("invalid input", "invalid_input", "input", 400)
                rows.append(item)
            return "id_rows", [], rows
    return _error("invalid input", "invalid_input", "input", 400)


def _encoding_format(body: dict) -> str | RequestError:
    if "encoding_format" not in body:
        return "float"
    value = body["encoding_format"]
    if value not in {"float", "base64"}:
        return _error("invalid encoding format", "invalid_encoding_format", "encoding_format", 400)
    return value


def _dimensions(body: dict, width: int) -> int | None | RequestError:
    if "dimensions" not in body:
        return None
    value = body["dimensions"]
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= width:
        return _error("invalid dimensions", "invalid_dimensions", "dimensions", 400)
    return value


def _normalize_prefix(prefix: list[float]) -> list[float]:
    norm = math.sqrt(sum(component * component for component in prefix))
    if norm == 0:
        return [0.0] * len(prefix)
    return [component / norm for component in prefix]
