from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from collections.abc import Callable

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from mlx_router.analytics import append_jsonl, classify_input, embed_stderr, package_dir, utc_now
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
    Job,
    RequestExpired,
    ShuttingDown,
    request_timing,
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


async def _embed_rows(
    queue: BatchQueue,
    items: list[PreparedInput],
    jobs: list[Job] | None = None,
) -> list:
    if not items:
        return []
    abort = threading.Event()
    try:
        submitted = await asyncio.to_thread(queue.submit, items, time.monotonic(), abort)
        if jobs is not None:
            jobs.extend(submitted)
        return [await asyncio.wrap_future(job.future) for job in submitted]
    except asyncio.CancelledError:
        queue.note_abort(abort)
        raise
    except (Busy, RequestExpired, ShuttingDown, InputTooLong, EmptyInput):
        raise
    except Exception as exc:
        raise RuntimeError("embedding failed") from exc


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
    analytics: tuple[str, str] | None = None,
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

    def _classify(raw: object) -> tuple[str, list[str]]:
        texts = [raw] if isinstance(raw, str) else raw if isinstance(raw, list) else []
        kinds: set[str] = set()
        files: list[str] = []
        for text in texts:
            if not isinstance(text, str):
                return "other", []
            kind, file = classify_input(text)
            kinds.add(kind)
            if file is not None and file not in files:
                files.append(file)
        if len(kinds) != 1:
            return "other", files
        return kinds.pop(), files

    async def embeddings(request: Request) -> Response:
        received = time.time()
        kind = "other"
        files: list[str] = []
        inputs: int | None = None
        tokens: int | None = None
        jobs: list[Job] = []

        def respond(response: Response, code: str | None) -> Response:
            if analytics is None:
                return response
            queue_wait_ms, forward_ms = request_timing(jobs)
            print(
                embed_stderr(kind, inputs, tokens, queue_wait_ms, forward_ms, response.status_code),
                file=sys.stderr,
            )
            assert analytics is not None
            project, model = analytics
            record = {
                "ts": utc_now(),
                "model": model,
                "project": project,
                "kind": kind,
                "files": files,
                "inputs": inputs,
                "tokens": tokens,
                "queue_wait_ms": queue_wait_ms,
                "forward_ms": forward_ms,
                "total_ms": round((time.time() - received) * 1000),
                "status": response.status_code,
                "error": code,
            }
            try:
                append_jsonl(package_dir(project, model) / "embeddings.jsonl", record)
            except OSError as exc:
                print(f"analytics append failed: {exc}", file=sys.stderr)
            return response

        def fail(
            message: str,
            type_: str,
            code: str,
            status: int,
            param: str | None = None,
        ) -> Response:
            return respond(_error(message, type_, code, status, param), code)

        raw = await _read_capped(request)
        if isinstance(raw, JSONResponse):
            return respond(raw, "request_too_large")
        try:
            body = json.loads(raw)
        except Exception:
            return fail("invalid input", "invalid_request_error", "invalid_input", 400)
        if not isinstance(body, dict):
            return fail("invalid input", "invalid_request_error", "invalid_input", 400)
        # The class comes from the input before the driver rewrites it.
        kind, files = _classify(body.get("input"))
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
            return fail("embedding failed", "server_error", "internal_error", 500)
        if isinstance(prepared, RequestError):
            return respond(
                _error(
                    prepared.message, prepared.type, prepared.code, prepared.status, prepared.param
                ),
                prepared.code,
            )
        inputs = len(prepared.items)
        tokens = prepared.usage_tokens
        try:
            vectors = await _embed_rows(queue, list(prepared.items), jobs)
        except EmptyInput:
            return fail("empty input", "invalid_request_error", "empty_input", 400, "input")
        except Busy:
            return fail("server busy", "rate_limit_error", "rate_limit_exceeded", 429)
        except RequestExpired:
            return fail("request expired", "server_error", "timeout", 408)
        except ShuttingDown:
            return fail("shutting down", "server_error", "shutting_down", 503)
        except InputTooLong:
            return fail(
                "context length exceeded",
                "invalid_request_error",
                "context_length_exceeded",
                400,
                "input",
            )
        except Exception:
            return fail("embedding failed", "server_error", "internal_error", 500)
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
        return respond(
            Response(
                await asyncio.to_thread(json.dumps, payload),
                media_type="application/json",
            ),
            None,
        )

    return Starlette(
        routes=[
            Route("/v1/models", models, methods=["GET"]),
            Route("/v1/embeddings", embeddings, methods=["POST"]),
        ]
    )
