"""OpenAI-compatible JSON, error, and SSE wire serialization helpers."""

from __future__ import annotations

import json
import traceback
from typing import Any

from fastapi.responses import JSONResponse

from ..core.errors import BadRequest, UpstreamError
from ..core.logging import logger
from .schemas import ErrorDetail, ErrorResponse


def wire_json(obj: Any) -> bytes:
    """Serialize an object to compact UTF-8 JSON bytes."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8", "replace")


def error_payload(
    message: str,
    error_type: str,
    code: int | str | None = None,
) -> dict[str, Any]:
    """Build an OpenAI-compatible error envelope dictionary."""
    detail = ErrorDetail(
        message=message,
        type=error_type,
        code=code if code is not None else error_type,
    )
    return ErrorResponse(error=detail).model_dump()


def error_response(
    status: int,
    message: str,
    error_type: str,
    code: int | str | None = None,
    *,
    close: bool = False,
) -> JSONResponse:
    """Build a JSONResponse carrying an OpenAI-compatible error envelope."""
    headers = {"Connection": "close"} if close else None
    return JSONResponse(
        status_code=status,
        content=error_payload(message, error_type, code),
        headers=headers,
    )


def exception_to_error(exc: BaseException) -> tuple[int, str, str, int | str | None]:
    """Map an exception to (http_status, error_type, public_message, error_code)."""
    if isinstance(exc, BadRequest):
        return exc.status, "invalid_request_error", str(exc), None
    if isinstance(exc, UpstreamError):
        status = exc.status
        error_type = exc.error_type
        message = str(exc)
        code = exc.code
    elif isinstance(exc, TimeoutError):
        status, error_type, message, code = 504, "timeout", "Timed out waiting for DeepSeek", None
    else:
        logger.log(f"Unexpected error: {exc!r}", "ERROR")
        logger.debug(traceback.format_exc())
        status, error_type, code = 500, "internal_error", None
        message = "Internal error in deepseekwebapi (run with --verbose for details)"
    if status >= 400:
        logger.log(message, "WARN")
    return status, error_type, message, code


def exception_to_response(exc: BaseException) -> tuple[int, JSONResponse]:
    """Convert an exception to an HTTP status code and JSONResponse."""
    status, error_type, message, code = exception_to_error(exc)
    return status, error_response(status, message, error_type, code)


def cors_headers() -> dict[str, str]:
    """Return permissive CORS headers when --cors is enabled."""
    return {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Expose-Headers": "Content-Type",
    }


def sse_line(obj: Any) -> bytes:
    """Format an object as an SSE data frame."""
    return b"data: " + wire_json(obj) + b"\n\n"


def stream_chunk_bytes(
    cid: str,
    created: int,
    model: str,
    delta: dict[str, Any],
    finish: str | None = None,
) -> bytes:
    """Encode an OpenAI chat.completion.chunk SSE frame."""
    return sse_line(
        {
            "id": cid,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }
    )
