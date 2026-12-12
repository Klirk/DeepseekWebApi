"""OpenAI-compatible FastAPI HTTP server."""

from __future__ import annotations

from .schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ErrorDetail,
    ErrorResponse,
    HealthResponse,
    ModelCard,
    ModelListResponse,
    StreamOptions,
    UsageInfo,
)
from .server import (
    ApiServer,
    HostValidator,
    ModelCatalog,
    bind_server_socket,
    create_fastapi_app,
    model_card,
)

__all__ = [
    "ApiServer",
    "ChatCompletionChoice",
    "ChatCompletionRequest",
    "ChatCompletionResponse",
    "ErrorDetail",
    "ErrorResponse",
    "HealthResponse",
    "HostValidator",
    "ModelCard",
    "ModelCatalog",
    "ModelListResponse",
    "StreamOptions",
    "UsageInfo",
    "bind_server_socket",
    "create_fastapi_app",
    "model_card",
]
