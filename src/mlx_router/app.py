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
from mlx_router.limits import MAX_BODY_BYTES, MAX_INPUT_ITEMS
from mlx_router.queue import (
    BatchQueue,
    Busy,
    EmptyInput,
    InputTooLong,
    RequestExpired,
    ShuttingDown,
    estimate_tokens,
)


def _error(message: str, type_: str, code: str, status: int) -> JSONResponse:
    return JSONResponse(openai_error(message, type_, code), status_code=status)


def _texts(raw: object) -> list[str] | None:
    if isinstance(raw, str):
        return [raw]
    if isinstance(raw, list) and all(isinstance(item, str) for item in raw):
        return list(raw)
    return None


def _too_large() -> JSONResponse:
    return _error("request too large", "invalid_request_error", "request_too_large", 413)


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


async def _embed_groups(queue: BatchQueue, groups: list[list[str]]) -> list:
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


def create_app(
    model_id: str,
    queue: BatchQueue,
    adapt: Callable[[str], str] | None = None,
) -> Starlette:
    async def models(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "object": "list",
                "data": [{"id": model_id, "object": "model"}],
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
        if body.get("model") != model_id:
            return _error(
                "model not found",
                "invalid_request_error",
                "model_not_found",
                404,
            )
        if "input" not in body:
            return _error("invalid input", "invalid_request_error", "invalid_input", 400)
        texts = _texts(body["input"])
        if texts is None:
            return _error("invalid input", "invalid_request_error", "invalid_input", 400)
        if adapt is not None:
            texts = [adapt(text) for text in texts]
        if len(texts) > MAX_INPUT_ITEMS:
            return _error("too many inputs", "invalid_request_error", "too_many_inputs", 400)
        try:
            groups = queue.split(texts)
        except EmptyInput:
            return _error("empty input", "invalid_request_error", "empty_input", 400)
        except InputTooLong:
            return _error(
                "context length exceeded",
                "invalid_request_error",
                "context_length_exceeded",
                400,
            )
        try:
            vectors = await _embed_groups(queue, groups)
        except Busy:
            return _error("server busy", "server_error", "busy", 429)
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
            )
        except Exception:
            return _error("embedding failed", "server_error", "internal_error", 500)
        estimated = sum(estimate_tokens(text) for text in texts)
        payload = {
            "object": "list",
            "model": model_id,
            "data": [
                {"object": "embedding", "index": index, "embedding": vector}
                for index, vector in enumerate(vectors)
            ],
            "usage": {"prompt_tokens": estimated, "total_tokens": estimated},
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
