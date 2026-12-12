"""OpenAI-compatible async HTTP server powered by FastAPI and Uvicorn."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import os
import socket
import time
import urllib.parse
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from starlette.types import Receive, Scope, Send

from .._version import __version__
from ..core.constants import MAX_REQUEST_BYTES, MODEL_IDS
from ..core.credentials import TokenExtractor
from ..core.errors import BadRequest, UpstreamError
from ..core.logging import logger
from ..service.app import App
from ..service.chat import ChatJob
from .responses import (
    cors_headers,
    error_payload,
    error_response,
    exception_to_error,
    exception_to_response,
    sse_line,
    stream_chunk_bytes,
)
from .schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    HealthResponse,
    ModelCard,
    ModelListResponse,
    UsageInfo,
)


class ModelCatalog:
    """OpenAI model descriptor factory."""

    @staticmethod
    def card(model_id: str) -> dict[str, Any]:
        """Build an OpenAI-compatible model metadata dictionary."""
        return ModelCard(id=model_id).model_dump()


class HostValidator:
    """Validates HTTP Host headers against local loopback addresses."""

    @staticmethod
    def is_local(host: str) -> bool:
        """Return True when the Host header refers to localhost or loopback."""
        normalized = host.strip().lower()
        if not normalized:
            return False
        if normalized.startswith("["):
            name = normalized[1 : normalized.find("]")] if "]" in normalized else normalized
        else:
            name = normalized.rsplit(":", 1)[0] if normalized.count(":") == 1 else normalized
        return name in ("127.0.0.1", "localhost", "::1") or name.endswith(".localhost")


class _GuardedStreamingResponse(StreamingResponse):
    """StreamingResponse guaranteeing cleanup even if the body iterator never starts."""

    def __init__(
        self,
        content: AsyncIterator[bytes],
        *,
        on_finalize: Callable[[bool], Awaitable[None]],
        **kwargs: Any,
    ) -> None:
        super().__init__(content, **kwargs)
        self._on_finalize = on_finalize

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        cancelled = False
        try:
            await super().__call__(scope, receive, send)
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            await self._on_finalize(cancelled)


def _finish_request(
    app_state: App,
    path: str,
    model: str,
    *,
    stream: bool,
    status: int,
    started: float,
) -> None:
    app_state.slots.release()
    elapsed = time.monotonic() - started
    app_state.record_request(model, status, elapsed)
    logger.log(f"POST {path} model={model} stream={stream} -> {status} ({elapsed:.1f}s)")


async def _parse_chat_request(request: Request) -> ChatCompletionRequest:
    chunks: list[bytes] = []
    total = 0
    async for chunk in request.stream():
        total += len(chunk)
        if total > MAX_REQUEST_BYTES:
            raise BadRequest("Request body too large", 413)
        chunks.append(chunk)
    raw = b"".join(chunks)
    if not raw.strip():
        raise BadRequest("Request body must be a JSON object")
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError, ValueError:
        raise BadRequest("Request body must be valid JSON") from None
    if not isinstance(parsed, dict):
        raise BadRequest("Request body must be a JSON object")
    try:
        return ChatCompletionRequest.model_validate(parsed)
    except ValidationError as exc:
        first = exc.errors()[0] if exc.errors() else None
        if first and first.get("loc") == ("messages",):
            raise BadRequest("'messages' must be a non-empty array") from exc
        msg = str(first.get("msg", "Invalid request body")) if first else "Invalid request body"
        raise BadRequest(msg) from exc


async def _complete_chat(job: ChatJob) -> tuple[int, JSONResponse]:
    content: list[str] = []
    reasoning: list[str] = []
    calls: list[dict[str, Any]] | None = None
    end: dict[str, Any] = {}
    events = job.run()
    try:
        async for event in events:
            match event:
                case ("content", text):
                    content.append(text)
                case ("reasoning", text):
                    reasoning.append(text)
                case ("tool_calls", parsed_calls):
                    calls = parsed_calls
                case ("end", end_payload):
                    end = end_payload
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        return exception_to_response(exc)
    finally:
        await events.aclose()

    if end.get("error"):
        err_status = int(end.get("status") or 502)
        err_type = str(end.get("type") or "upstream_error")
        logger.log(end["error"], "WARN")
        return err_status, error_response(err_status, end["error"], err_type, end.get("code"))

    message: dict[str, Any] = {"role": "assistant", "content": "".join(content)}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    if calls:
        message["tool_calls"] = calls
        if not message["content"]:
            message["content"] = None

    raw_usage = end.get("usage")
    usage = UsageInfo.model_validate(raw_usage) if isinstance(raw_usage, dict) else UsageInfo()
    payload = ChatCompletionResponse(
        id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
        created=int(time.time()),
        model=job.model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=message,
                finish_reason=str(end.get("finish_reason", "stop")),
            )
        ],
        usage=usage,
    )
    return 200, JSONResponse(status_code=200, content=payload.model_dump())


async def _stream_chat(
    request: Request,
    app_state: App,
    job: ChatJob,
    started: float,
) -> Response:
    events: AsyncGenerator[Any] | None = None
    finalized = False
    stream_status = 200

    async def finalize_stream(cancelled: bool = False) -> None:
        nonlocal finalized, stream_status
        if finalized:
            return
        finalized = True
        if cancelled:
            stream_status = 499
        try:
            if events is not None:
                await events.aclose()
        finally:
            _finish_request(
                app_state,
                request.url.path,
                job.model,
                stream=True,
                status=stream_status,
                started=started,
            )

    try:
        events = job.run()
        await anext(events)
    except StopAsyncIteration:
        stream_status = 502
        await finalize_stream()
        return error_response(502, "DeepSeek returned nothing", "upstream_error")
    except asyncio.CancelledError:
        await finalize_stream(cancelled=True)
        raise
    except Exception as exc:
        status, response = exception_to_response(exc)
        stream_status = status
        await finalize_stream()
        return response

    cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    async def sse_generator() -> AsyncIterator[bytes]:
        nonlocal stream_status
        try:
            yield stream_chunk_bytes(cid, created, job.model, {"role": "assistant", "content": ""})
            try:
                async for event in events:
                    if await request.is_disconnected():
                        stream_status = 499
                        return
                    match event:
                        case ("reasoning", text):
                            yield stream_chunk_bytes(
                                cid, created, job.model, {"reasoning_content": text}
                            )
                        case ("content", text):
                            yield stream_chunk_bytes(cid, created, job.model, {"content": text})
                        case ("tool_calls", parsed_calls):
                            yield stream_chunk_bytes(
                                cid,
                                created,
                                job.model,
                                {
                                    "tool_calls": [
                                        {
                                            "index": i,
                                            "id": c["id"],
                                            "type": "function",
                                            "function": c["function"],
                                        }
                                        for i, c in enumerate(parsed_calls)
                                    ]
                                },
                            )
                        case ("ping", _):
                            yield b": keep-alive\n\n"
                        case ("end", end_payload):
                            if end_payload.get("error"):
                                stream_status = int(end_payload.get("status") or 502)
                                err_type = str(end_payload.get("type") or "upstream_error")
                                logger.log(end_payload["error"], "WARN")
                                code = end_payload.get("code") or "upstream_error"
                                yield sse_line(error_payload(end_payload["error"], err_type, code))
                            else:
                                yield stream_chunk_bytes(
                                    cid,
                                    created,
                                    job.model,
                                    {},
                                    end_payload.get("finish_reason", "stop"),
                                )
                                if job.include_usage:
                                    yield sse_line(
                                        {
                                            "id": cid,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": job.model,
                                            "choices": [],
                                            "usage": end_payload.get("usage"),
                                        }
                                    )
            except asyncio.CancelledError:
                stream_status = 499
                raise
            except Exception as exc:
                stream_status, err_type, message, code = exception_to_error(exc)
                yield sse_line(error_payload(message, err_type, code))
            yield b"data: [DONE]\n\n"
        finally:
            await finalize_stream()

    return _GuardedStreamingResponse(
        sse_generator(),
        on_finalize=lambda cancelled: finalize_stream(cancelled=cancelled),
        status_code=200,
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _check_request_guards(request: Request, app_state: App) -> Response | None:
    host = request.headers.get("host") or ""
    if app_state.check_host and not HostValidator.is_local(host):
        logger.log(f"Blocked a request for host {host!r} (only localhost is allowed)", "WARN")
        app_state.record_request("(blocked host)", 403, 0.0)
        return error_response(
            403,
            "Use http://127.0.0.1 or http://localhost to reach this server "
            "(DNS-rebinding protection)",
            "forbidden",
            close=True,
        )

    cors_enabled = app_state.cors
    if request.method == "OPTIONS":
        if not cors_enabled:
            return error_response(
                405,
                "CORS is disabled; start the server with --cors",
                "method_not_allowed",
                close=True,
            )
        return Response(
            status_code=204,
            headers={
                **cors_headers(),
                "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
                "Access-Control-Allow-Headers": "Authorization, Content-Type, X-Api-Key",
                "Access-Control-Max-Age": "86400",
            },
        )

    expected_key = app_state.api_key
    if expected_key:
        auth = request.headers.get("authorization") or ""
        supplied = (
            auth[7:].strip()
            if auth[:7].lower() == "bearer "
            else (request.headers.get("x-api-key") or "").strip()
        )
        if not hmac.compare_digest(supplied.encode("utf-8"), expected_key.encode("utf-8")):
            client_host = request.client.host if request.client else "unknown"
            logger.log(f"Rejected a request from {client_host}: wrong or missing API key", "WARN")
            app_state.record_request("(wrong API key)", 401, 0.0)
            resp = error_response(
                401, "Invalid or missing API key", "authentication_error", close=True
            )
            if cors_enabled:
                resp.headers.update(cors_headers())
            return resp

    if request.method == "POST":
        raw_len = request.headers.get("content-length")
        if raw_len is not None:
            try:
                size = int(raw_len)
            except ValueError:
                return error_response(
                    400, "Invalid Content-Length header", "invalid_request_error", close=True
                )
            if size < 0 or size > MAX_REQUEST_BYTES:
                return error_response(
                    413, "Request body too large", "invalid_request_error", close=True
                )
    return None


def _register_exception_handlers(api: FastAPI) -> None:
    @api.exception_handler(BadRequest)
    async def bad_request_handler(_request: Request, exc: BadRequest) -> JSONResponse:
        return error_response(exc.status, str(exc), "invalid_request_error")

    @api.exception_handler(UpstreamError)
    async def upstream_error_handler(_request: Request, exc: UpstreamError) -> JSONResponse:
        _, resp = exception_to_response(exc)
        return resp

    @api.exception_handler(TimeoutError)
    async def timeout_handler(_request: Request, exc: TimeoutError) -> JSONResponse:
        _, resp = exception_to_response(exc)
        return resp

    @api.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        first = exc.errors()[0] if exc.errors() else None
        msg = str(first.get("msg", "Invalid request body")) if first else "Invalid request body"
        return error_response(400, msg, "invalid_request_error")

    @api.exception_handler(StarletteHTTPException)
    async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        if exc.status_code == 404:
            path = request.url.path.rstrip("/") or "/"
            return error_response(404, f"Unknown endpoint: {path}", "not_found")
        if exc.status_code == 405:
            return error_response(405, str(exc.detail), "method_not_allowed")
        return error_response(exc.status_code, str(exc.detail), "invalid_request_error")

    @api.exception_handler(Exception)
    async def unhandled_exception_handler(_request: Request, exc: Exception) -> JSONResponse:
        _, resp = exception_to_response(exc)
        return resp


def create_fastapi_app(app_state: App, *, manage_lifespan: bool = True) -> FastAPI:
    """Create a configured FastAPI application bound to an App runtime."""

    @asynccontextmanager
    async def lifespan(_api: FastAPI) -> AsyncGenerator[None]:
        if manage_lifespan:
            await app_state.startup()
        try:
            yield
        finally:
            if manage_lifespan:
                await app_state.aclose()

    api = FastAPI(
        title="DeepSeekWebAPI",
        version=__version__,
        lifespan=lifespan,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )

    @api.middleware("http")
    async def security_and_cors_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        blocked = _check_request_guards(request, app_state)
        if blocked is not None:
            return blocked
        response = await call_next(request)
        if app_state.cors:
            response.headers.update(cors_headers())
        return response

    _register_exception_handlers(api)

    @api.get("/", response_model=HealthResponse)
    @api.get("/health", response_model=HealthResponse)
    @api.get("/v1", response_model=HealthResponse)
    @api.get("/v1/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        creds = await asyncio.to_thread(app_state.store.get)
        logged_in = bool(TokenExtractor.extract(creds.get("token")))
        return HealthResponse(version=__version__, logged_in=logged_in)

    @api.get("/v1/models", response_model=ModelListResponse)
    @api.get("/models", response_model=ModelListResponse)
    async def list_models() -> ModelListResponse:
        return ModelListResponse(data=[ModelCard(id=m) for m in MODEL_IDS])

    @api.get("/v1/models/{model_id:path}", response_model=ModelCard)
    @api.get("/models/{model_id:path}", response_model=ModelCard)
    async def get_model(model_id: str) -> ModelCard:
        return ModelCard(id=urllib.parse.unquote(model_id))

    @api.post("/v1/chat/completions")
    @api.post("/chat/completions")
    async def chat_completions(request: Request) -> Response:
        started = time.monotonic()
        req_model = await _parse_chat_request(request)
        job = ChatJob(app_state, req_model.model_dump())
        try:
            async with asyncio.timeout(300.0):
                await app_state.slots.acquire()
        except TimeoutError:
            return error_response(
                503, "Too many concurrent requests; try again shortly", "overloaded"
            )

        if job.stream:
            return await _stream_chat(request, app_state, job, started)

        status = 200
        try:
            status, response = await _complete_chat(job)
            return response
        except asyncio.CancelledError:
            status = 499
            raise
        finally:
            _finish_request(
                app_state,
                request.url.path,
                job.model,
                stream=False,
                status=status,
                started=started,
            )

    return api


def bind_server_socket(host: str, port: int) -> socket.socket:
    """Bind a TCP listening socket immediately so port conflicts fail synchronously."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family=family, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
    if os.name != "nt":
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((host, port))
        sock.set_inheritable(True)
    except OSError:
        sock.close()
        raise
    return sock


class ApiServer:
    """Uvicorn ASGI server wrapper bound to an App runtime and pre-bound TCP socket."""

    def __init__(
        self,
        address: tuple[str, int],
        app: App,
        *,
        manage_lifespan: bool = True,
    ) -> None:
        host, port = address
        self.app = app
        self._socket = bind_server_socket(host, port)
        addr = self._socket.getsockname()
        self.server_address: tuple[str, int] = (str(addr[0]), int(addr[1]))
        self.fastapi_app = create_fastapi_app(app, manage_lifespan=manage_lifespan)
        config = uvicorn.Config(
            self.fastapi_app,
            host=host,
            port=self.server_address[1],
            log_config=None,
            access_log=False,
            timeout_keep_alive=60,
        )
        self._server = uvicorn.Server(config)

    async def serve(self) -> None:
        """Serve requests asynchronously on the active event loop until shutdown."""
        try:
            await self._server.serve(sockets=[self._socket])
        finally:
            self.server_close()

    def serve_forever(self) -> None:
        """Run the Uvicorn server event loop in the current thread until stopped."""
        try:
            self._server.run(sockets=[self._socket])
        finally:
            self.server_close()

    def shutdown(self) -> None:
        """Request graceful server shutdown (thread-safe)."""
        self._server.should_exit = True

    def server_close(self) -> None:
        """Close the pre-bound listening socket if still open."""
        with contextlib.suppress(OSError):
            self._socket.close()


model_card = ModelCatalog.card
