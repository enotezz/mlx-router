from __future__ import annotations

import asyncio
import time

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from mlx_router.errors import openai_error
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


def _groups(queue: BatchQueue, texts: list[str]) -> list[list[str]]:
    if not texts or any(text == "" for text in texts):
        raise EmptyInput()
    groups: list[list[str]] = []
    current: list[str] = []
    current_tokens = 0
    for text in texts:
        tokens = estimate_tokens(text)
        if tokens > queue.max_input_tokens or tokens > queue.batch_max_tokens:
            raise InputTooLong()
        if current and (
            len(current) >= queue.batch_max_items
            or current_tokens + tokens > queue.batch_max_tokens
        ):
            groups.append(current)
            current = []
            current_tokens = 0
        current.append(text)
        current_tokens += tokens
    groups.append(current)
    return groups


def create_app(model_id: str, queue: BatchQueue) -> Starlette:
    async def models(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "object": "list",
                "data": [{"id": model_id, "object": "model"}],
            }
        )

    async def embeddings(request: Request) -> JSONResponse:
        try:
            body = await request.json()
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
        try:
            groups = _groups(queue, texts)
        except EmptyInput:
            return _error("empty input", "invalid_request_error", "empty_input", 400)
        except InputTooLong:
            return _error(
                "context length exceeded",
                "invalid_request_error",
                "context_length_exceeded",
                400,
            )
        vectors: list = []
        started: float | None = None
        for index, group in enumerate(groups):
            try:
                if index == 0:
                    job = queue.try_submit(group, time.monotonic())
                    started = job.accepted_at
                else:
                    assert started is not None
                    deadline = started + queue.ttl_seconds
                    job = await asyncio.to_thread(queue.submit_waiting, group, deadline)
            except Busy:
                return _error("server busy", "server_error", "busy", 429)
            except RequestExpired:
                return _error("request expired", "server_error", "timeout", 408)
            except ShuttingDown:
                return _error("shutting down", "server_error", "shutting_down", 503)
            try:
                vectors.extend(await asyncio.wrap_future(job.future))
            except RequestExpired:
                return _error("request expired", "server_error", "timeout", 408)
            except ShuttingDown:
                return _error("shutting down", "server_error", "shutting_down", 503)
            except Exception as exc:
                return _error(str(exc), "server_error", "internal_error", 500)
        estimated = sum(estimate_tokens(text) for text in texts)
        return JSONResponse(
            {
                "object": "list",
                "model": model_id,
                "data": [
                    {"object": "embedding", "index": index, "embedding": vector}
                    for index, vector in enumerate(vectors)
                ],
                "usage": {"prompt_tokens": estimated, "total_tokens": estimated},
            }
        )

    return Starlette(
        routes=[
            Route("/v1/models", models, methods=["GET"]),
            Route("/v1/embeddings", embeddings, methods=["POST"]),
        ]
    )
