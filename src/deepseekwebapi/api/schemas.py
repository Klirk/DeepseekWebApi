"""Pydantic v2 request and response schemas for the OpenAI-compatible HTTP API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class StreamOptions(BaseModel):
    """OpenAI stream_options configuration."""

    model_config = ConfigDict(extra="allow")

    include_usage: bool | None = False


class ChatCompletionRequest(BaseModel):
    """Validated OpenAI-compatible chat completion request payload."""

    model_config = ConfigDict(extra="allow")

    model: str | None = "deepseek-web"
    messages: list[dict[str, Any]] = Field(min_length=1)
    stream: bool | None = False
    stream_options: StreamOptions | None = None
    tools: list[dict[str, Any]] | None = None
    tool_choice: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    ref_file_ids: list[str] | None = None
    thinking_enabled: bool | None = None
    search_enabled: bool | None = None

    @field_validator("model", mode="before")
    @classmethod
    def _normalize_model(cls, value: Any) -> str:
        if isinstance(value, str) and value.strip():
            return value.strip()
        return "deepseek-web"


class HealthResponse(BaseModel):
    """Health check response body."""

    status: Literal["ok"] = "ok"
    service: str = "deepseekwebapi"
    version: str
    logged_in: bool


class ModelCard(BaseModel):
    """OpenAI-compatible model metadata descriptor."""

    id: str
    object: Literal["model"] = "model"
    created: int = 1767225600
    owned_by: str = "deepseek-web"


class ModelListResponse(BaseModel):
    """OpenAI-compatible model list response."""

    object: Literal["list"] = "list"
    data: list[ModelCard]


class UsageInfo(BaseModel):
    """Token usage summary."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionChoice(BaseModel):
    """Single choice in a non-streaming chat completion response."""

    index: int = 0
    message: dict[str, Any]
    finish_reason: str = "stop"


class ChatCompletionResponse(BaseModel):
    """Non-streaming OpenAI chat completion response."""

    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageInfo


class ErrorDetail(BaseModel):
    """OpenAI-compatible error detail."""

    message: str
    type: str
    code: Any = None


class ErrorResponse(BaseModel):
    """OpenAI-compatible error envelope."""

    error: ErrorDetail
