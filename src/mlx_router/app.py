from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from mlx_router.errors import openai_error
from mlx_router.limits import MAX_BODY_BYTES
from mlx_router.prepare import (
    PreparedInput,
    RequestError,
    encode_embeddings,
    prepare_embeddings,
)
from mlx_router.queue import (
    BatchQueue,
    Busy,
    EmptyInput,
    InputTooLong,
    RequestExpired,
    ShuttingDown,
)


def _error(
    message: str,
    type_: str,
    code: str,
    status: int,
    param: str | None = None,
) -> JSONResponse:
    return JSONResponse(openai_error(message, type_, code, param), status_code=status)


def _too_large() -> JSONResponse:
    return _error("request too large", "invalid_request_error", "request_too_large", 400)


async def _read_capped(request: Request) -> bytes | JSONResponse:
    declared = request.headers.get("content-length")
    if declared is not None:
        try:
            if int(declared) > MAX_BODY_BYTES:
                return _too_large()
        except ValueError:
            pass
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_BODY_BYTES:
            return _too_large()
        chunks.append(chunk)
    return b"".join(chunks)


async def _embed_groups(queue: BatchQueue, groups: list[list[PreparedInput]]) -> list:
    vectors: list = []
    started: float | None = None
    for index, group in enumerate(groups):
        abort: threading.Event | None = None
        try:
            if index == 0:
                job = queue.try_submit(group, time.monotonic())
                started = job.accepted_at
            else:
                assert started is not None
                deadline = started + queue.ttl_seconds
                abort = threading.Event()
                job = await asyncio.to_thread(queue.submit_waiting, group, deadline, abort)
            vectors.extend(await asyncio.wrap_future(job.future))
        except asyncio.CancelledError:
            if abort is not None:
                queue.note_abort(abort)
            raise
        except (Busy, RequestExpired, ShuttingDown, InputTooLong):
            raise
        except Exception as exc:
            raise RuntimeError("embedding failed") from exc
    return vectors


def _adapt_strings(raw: object, adapt: Callable[[str], str]) -> object | None:
    if isinstance(raw, str):
        return adapt(raw)
    if isinstance(raw, list) and raw and all(isinstance(item, str) for item in raw):
        return [adapt(item) for item in raw]
    return None


def create_app(
    model_id: str,
    queue: BatchQueue,
    embedder: object,
    created: int,
    *,
    max_request_inputs: int,
    max_request_tokens: int,
    adapt: Callable[[str], str] | None = None,
) -> Starlette:
    tokenize_lock = threading.Lock()

    def tokenize(texts: list[str]) -> list[list[int]]:
        with tokenize_lock:
            return embedder.tokenize(texts)

    async def models(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "object": "list",
                "data": [
                    {
                        "id": model_id,
                        "object": "model",
                        "created": created,
                        "owned_by": "mlx-router",
                    }
                ],
            }
        )

    async def embeddings(request: Request) -> Response:
        raw = await _read_capped(request)
        if isinstance(raw, JSONResponse):
            return raw
        try:
            body = json.loads(raw)
        except Exception:
            return _error("invalid input", "invalid_request_error", "invalid_input", 400)
        if not isinstance(body, dict):
            return _error("invalid input", "invalid_request_error", "invalid_input", 400)
        if adapt is not None and "input" in body:
            adapted = _adapt_strings(body["input"], adapt)
            if adapted is not None:
                body = {**body, "input": adapted}
        try:
            prepared = await asyncio.to_thread(
                prepare_embeddings,
                body,
                model_id=model_id,
                width=embedder.width,
                vocab_size=embedder.vocab_size,
                max_input_tokens=queue.max_input_tokens,
                max_request_inputs=max_request_inputs,
                max_request_tokens=max_request_tokens,
                tokenize=tokenize,
            )
        except Exception:
            return _error("embedding failed", "server_error", "internal_error", 500)
        if isinstance(prepared, RequestError):
            return _error(
                prepared.message,
                prepared.type,
                prepared.code,
                prepared.status,
                prepared.param,
            )
        try:
            groups = queue.split(list(prepared.items))
        except EmptyInput:
            return _error("empty input", "invalid_request_error", "empty_input", 400, "input")
        except InputTooLong:
            return _error(
                "context length exceeded",
                "invalid_request_error",
                "context_length_exceeded",
                400,
                "input",
            )
        try:
            vectors = await _embed_groups(queue, groups)
        except Busy:
            return _error("server busy", "rate_limit_error", "rate_limit_exceeded", 429)
        except RequestExpired:
            return _error("request expired", "server_error", "timeout", 408)
        except ShuttingDown:
            return _error("shutting down", "server_error", "shutting_down", 503)
        except InputTooLong:
            return _error(
                "context length exceeded",
                "invalid_request_error",
                "context_length_exceeded",
                400,
                "input",
            )
        except Exception:
            return _error("embedding failed", "server_error", "internal_error", 500)
        encoded = encode_embeddings(
            vectors,
            dimensions=prepared.dimensions,
            encoding_format=prepared.encoding_format,
            width=embedder.width,
        )
        usage = prepared.usage_tokens
        payload = {
            "object": "list",
            "model": model_id,
            "data": [
                {"object": "embedding", "index": index, "embedding": vector}
                for index, vector in enumerate(encoded)
            ],
            "usage": {"prompt_tokens": usage, "total_tokens": usage},
        }
        return Response(
            await asyncio.to_thread(json.dumps, payload),
            media_type="application/json",
        )

    return Starlette(
        routes=[
            Route("/v1/models", models, methods=["GET"]),
            Route("/v1/embeddings", embeddings, methods=["POST"]),
        ]
    )
