"""Async chat completion orchestration against DeepSeek web."""

from __future__ import annotations

import asyncio
import secrets
import time
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypedDict

import httpx

from ..core.constants import (
    AUTH_ERROR_CODES,
    COMPLETION_PATH,
    CONTINUE_PATH,
    MAX_CONTINUES,
    SETUP_RETRIES,
    SETUP_RETRY_DELAY,
)
from ..core.errors import AuthError, BadRequest, PowError, RateLimitError, UpstreamError
from ..core.jsonutils import JsCodec
from ..core.logging import logger
from ..protocol.prompt import ModelOptionsResolver, PromptBuilder
from ..protocol.stream import (
    FINISH_REASONS,
    CitationFormatter,
    DeepSeekStreamParser,
    StreamDelta,
    TokenEstimator,
)
from ..protocol.tools import DeepSeekToolCallParser, ToolContext
from ..upstream.images import ImageLoader

if TYPE_CHECKING:
    from .app import App

REPAIR_INSTRUCTIONS = [
    "Your previous response used an invalid tool envelope and was rejected.",
    "Retry the requested next action from scratch. Follow the client tool contract exactly, "
    "including its _nonce binding and argument schema. Do not emit bare JSON or unbound DSML.",
]
INCOMPLETE_STREAM_MESSAGE = (
    "DeepSeek web session ended before completion (no FINISHED signal received) - likely a "
    "dropped session or a network interruption upstream. Retry the request."
)


class UsageDict(TypedDict):
    """Token usage summary attached to completion end events."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


type ChatEvent = (
    tuple[Literal["start"], None]
    | tuple[Literal["reasoning", "content"], str]
    | tuple[Literal["tool_calls"], list[dict[str, Any]]]
    | tuple[Literal["ping"], None]
    | tuple[Literal["end"], dict[str, Any]]
)


@dataclass(slots=True)
class _RoundOutput:
    """Accumulated plain content and reasoning from one tool round."""

    content: str = ""
    reasoning: str = ""


@dataclass(slots=True)
class _ToolRoundResult:
    """Finalized tool-calling round output and parsed calls."""

    content_text: Any = ""
    calls: list[dict[str, Any]] | None = None
    end: dict[str, Any] | None = None
    reasoning_text: str = ""


class RetryPolicy:
    """Async exponential-backoff retry policy for transient upstream setup errors."""

    @staticmethod
    def is_transient(exc: UpstreamError) -> bool:
        """Return True for bare 5xx network/PoW failures without a DeepSeek error code."""
        return type(exc) in (UpstreamError, PowError) and exc.status >= 500 and exc.code is None

    @classmethod
    async def execute[T](
        cls,
        fn: Callable[[], Awaitable[T]],
        retries: int | None = None,
    ) -> T:
        """Execute async fn with retries for transient upstream setup failures."""
        max_retries = SETUP_RETRIES if retries is None else retries
        for attempt in range(max_retries + 1):
            try:
                return await fn()
            except UpstreamError as exc:
                if attempt >= max_retries or not cls.is_transient(exc):
                    raise
                logger.log(f"{exc} - retrying ({attempt + 1}/{max_retries})", "WARN")
                jitter = secrets.randbelow(250) / 1000.0
                await asyncio.sleep(SETUP_RETRY_DELAY * (2**attempt) + jitter)
        raise AssertionError("unreachable")


class ChatJob:
    """Executes one OpenAI-compatible chat completion request against chat.deepseek.com."""

    def __init__(self, app: App, body: object) -> None:
        if not isinstance(body, dict):
            raise BadRequest("Request body must be a JSON object")
        messages = body.get("messages")
        if not isinstance(messages, list) or not messages:
            raise BadRequest("'messages' must be a non-empty array")
        self.app = app
        self.client = app.client
        self.body = body
        model = body.get("model")
        self.model = model.strip() if isinstance(model, str) and model.strip() else "deepseek-web"
        self.messages = [m for m in messages if isinstance(m, dict)]
        self.stream = body.get("stream") is True
        options = body.get("stream_options")
        self.include_usage = isinstance(options, dict) and options.get("include_usage") is True
        tools = body.get("tools")
        self.tool_choice = body.get("tool_choice")
        has_tools = isinstance(tools, list) and len(tools) > 0 and self.tool_choice != "none"
        self.tool_ctx = ToolContext(tools) if has_tools else None
        self.model_type, self.thinking, self.search = ModelOptionsResolver.resolve(self.model, body)
        if self.search:
            self.citation_mode = "strip" if "search-silent" in self.model.lower() else "number"
        else:
            self.citation_mode = "off"
        refs = body.get("ref_file_ids")
        self.extra_file_ids = (
            [r for r in refs if isinstance(r, str) and r] if isinstance(refs, list) else []
        )
        self.ref_file_ids: list[str] = []
        self.prompt = ""

    def build_prompt(self, has_images: bool = False) -> str:
        """Build the upstream prompt string, enforcing tool and response_format contracts."""
        if self.tool_ctx is not None:
            tool_prompt = PromptBuilder.serialize_tool_prompt(
                self.tool_ctx.tools, self.tool_ctx.nonce
            )
            prompt = PromptBuilder.build_tool_conversation_prompt(self.messages, tool_prompt)
            choice = self.tool_choice
            if choice == "required":
                prompt += "\n\nYou MUST call at least one of the available tools now."
            elif isinstance(choice, dict):
                fn = choice.get("function") if isinstance(choice.get("function"), dict) else {}
                if isinstance(fn.get("name"), str) and fn["name"]:
                    prompt += f'\n\nYou MUST call the tool "{fn["name"]}" now.'
        else:
            prompt = PromptBuilder.messages_to_prompt(self.messages, self.app.history_window)
        response_format = self.body.get("response_format")
        if isinstance(response_format, dict):
            if response_format.get("type") == "json_object":
                prompt += "\n\nRespond with a single valid JSON object and nothing else."
            elif response_format.get("type") == "json_schema":
                spec = response_format.get("json_schema")
                schema = spec.get("schema") if isinstance(spec, dict) else None
                prompt += (
                    "\n\nRespond with a single valid JSON value that matches this JSON Schema, "
                    "and nothing else:\n" + JsCodec.stringify(schema if schema is not None else {})
                )
        if not prompt.strip() and not has_images:
            raise BadRequest("The messages contain no text to send")
        return prompt

    async def _open(self, access: str, prompt: str) -> tuple[str, AsyncExitStack, httpx.Response]:
        sid = await self.client.create_session(access)
        payload = {
            "chat_session_id": sid,
            "parent_message_id": None,
            "model_type": self.model_type,
            "prompt": prompt,
            "ref_file_ids": self.ref_file_ids,
            "thinking_enabled": self.thinking,
            "search_enabled": self.search,
            "action": None,
            "preempt": False,
        }
        stream_stack = AsyncExitStack()
        try:
            resp = await stream_stack.enter_async_context(
                self.client.open_stream(access, COMPLETION_PATH, payload)
            )
        except BaseException:
            await stream_stack.aclose()
            self.client.delete_session_async(access, sid)
            raise
        return sid, stream_stack, resp

    @staticmethod
    def _raise_stream_error(code: Any, message: str) -> None:
        if code in AUTH_ERROR_CODES:
            raise AuthError(
                f"DeepSeek rejected the login token ({message}). Run the 'login' command again.",
                code=code,
            )
        if code == "input_exceeds_limit":
            raise UpstreamError(message, status=400, code="context_length_exceeded")
        lowered = message.lower()
        if (
            code == 429
            or "too many" in lowered
            or "rate limit" in lowered
            or "rate_limit" in lowered
            or ("rate" in lowered and "limit" in lowered)
        ):
            raise RateLimitError(message, code=code)
        raise UpstreamError(message, 502, code=code)

    async def _upstream_events(
        self,
        access: str,
        sid: str,
        initial_stack: AsyncExitStack,
        initial_resp: httpx.Response,
        parser: DeepSeekStreamParser,
    ) -> AsyncIterator[StreamDelta]:
        continues = 0
        current_stack: AsyncExitStack | None = initial_stack
        current_resp = initial_resp
        while True:
            parser.begin_stream()
            try:
                async for line in current_resp.aiter_lines():
                    for event in parser.feed(line):
                        yield event
                    if parser.terminal:
                        break
            except (httpx.HTTPError, OSError) as exc:
                raise UpstreamError(
                    f"Lost the connection to DeepSeek mid-answer: {exc}", 502
                ) from exc
            finally:
                if current_stack is not None:
                    await current_stack.aclose()
                    current_stack = None

            if parser.stream_error is not None:
                code, message = parser.stream_error
                self._raise_stream_error(code, message)
            if not parser.terminal:
                logger.debug(
                    f"Stream ended without terminal status: status={parser.status!r} "
                    f"lines={parser.lines_seen} events={parser.data_events} "
                    f"trace={parser.trace_events!r}"
                )
            if (
                parser.status == "INCOMPLETE"
                and self.app.auto_continue
                and continues < MAX_CONTINUES
                and parser.response_message_id is not None
            ):
                continues += 1
                logger.debug(
                    f"DeepSeek cut the answer off; continuing ({continues}/{MAX_CONTINUES})"
                )
                next_stack = AsyncExitStack()
                current_stack = next_stack
                try:
                    current_resp = await next_stack.enter_async_context(
                        self.client.open_stream(
                            access,
                            CONTINUE_PATH,
                            {
                                "chat_session_id": sid,
                                "message_id": parser.response_message_id,
                                "fallback_to_resume": True,
                            },
                        )
                    )
                except BaseException:
                    await next_stack.aclose()
                    current_stack = None
                    raise
                continue
            return

    def _end_info(
        self, parser: DeepSeekStreamParser, content: str, reasoning: str
    ) -> dict[str, Any]:
        status = parser.status
        if not status or status == "WIP":
            return {"error": INCOMPLETE_STREAM_MESSAGE, "code": "incomplete_stream"}
        if status == "CONTEXT_LENGTH_EXCEEDED" and not content.strip():
            return {
                "error": "The conversation is too long for DeepSeek web (context length exceeded).",
                "code": "context_length_exceeded",
                "type": "invalid_request_error",
                "status": 400,
            }
        if parser.model_type and parser.model_type != self.model_type:
            logger.debug(
                f"DeepSeek answered with model_type={parser.model_type} "
                f"(asked for {self.model_type})"
            )
        completion = TokenEstimator.estimate(content + reasoning)
        total = parser.token_usage
        if isinstance(total, int) and total > 0:
            completion = min(completion, total)
            prompt_tokens = total - completion
        else:
            prompt_tokens = TokenEstimator.estimate(self.prompt)
            total = prompt_tokens + completion
        return {
            "finish_reason": FINISH_REASONS.get(status, "stop"),
            "status": status,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion,
                "total_tokens": total,
            },
        }

    async def _tool_round(
        self,
        access: str,
        sid: str,
        stream_stack: AsyncExitStack,
        resp: httpx.Response,
        parser: DeepSeekStreamParser,
        cites: CitationFormatter,
        out: _RoundOutput,
    ) -> AsyncIterator[ChatEvent]:
        content: list[str] = []
        reasoning: list[str] = []
        last_output = time.monotonic()
        async for kind, text in self._upstream_events(access, sid, stream_stack, resp, parser):
            if kind == "reasoning":
                reasoning.append(text)
                last_output = time.monotonic()
                yield "reasoning", text
            else:
                content.append(cites.feed(text))
                if time.monotonic() - last_output > 10:
                    last_output = time.monotonic()
                    yield "ping", None
        content.append(cites.flush())
        content.append(cites.references(parser.search_results))
        out.content = "".join(content)
        out.reasoning = "".join(reasoning)

    async def _run_plain_stream(
        self,
        access: str,
        sid: str,
        stream_stack: AsyncExitStack,
        resp: httpx.Response,
        parser: DeepSeekStreamParser,
        cites: CitationFormatter,
    ) -> AsyncIterator[ChatEvent]:
        content: list[str] = []
        reasoning: list[str] = []
        async for kind, text in self._upstream_events(access, sid, stream_stack, resp, parser):
            if kind == "content":
                text = cites.feed(text)
                if not text:
                    continue
                content.append(text)
            else:
                reasoning.append(text)
            yield kind, text
        tail = cites.flush() + cites.references(parser.search_results)
        if tail:
            content.append(tail)
            yield "content", tail
        yield "end", self._end_info(parser, "".join(content), "".join(reasoning))

    async def _execute_tool_round(
        self,
        access: str,
        sid: str,
        stream_stack: AsyncExitStack,
        resp: httpx.Response,
        prior_reasoning: str,
        ctx: ToolContext,
        result: _ToolRoundResult,
    ) -> AsyncIterator[ChatEvent]:
        parser = DeepSeekStreamParser()
        cites = CitationFormatter(self.citation_mode)
        round_out = _RoundOutput()
        async for event in self._tool_round(
            access, sid, stream_stack, resp, parser, cites, round_out
        ):
            yield event
        total_reasoning = prior_reasoning + round_out.reasoning
        end = self._end_info(parser, round_out.content, total_reasoning)
        result.end = end
        result.reasoning_text = total_reasoning
        if end.get("error"):
            result.content_text = ""
            result.calls = None
            return
        content_text, calls = DeepSeekToolCallParser.parse(
            round_out.content, f"call-{int(time.time() * 1000)}", ctx
        )
        result.content_text = content_text
        result.calls = calls

    async def _run_tool_stream(
        self,
        access: str,
        sid: str,
        stream_stack: AsyncExitStack,
        resp: httpx.Response,
        sessions: list[str],
        ctx: ToolContext,
    ) -> AsyncIterator[ChatEvent]:
        result = _ToolRoundResult()
        async for event in self._execute_tool_round(
            access, sid, stream_stack, resp, "", ctx, result
        ):
            yield event
        end = result.end or {}
        if end.get("error"):
            yield "end", end
            return

        if DeepSeekToolCallParser.has_malformed_intent(result.content_text, ctx):
            logger.log(
                "DeepSeek emitted a malformed tool call; retrying once in a fresh session",
                "WARN",
            )
            self.client.delete_session_async(access, sid)
            sessions.remove(sid)
            sid, repair_stack, repair_resp = await self._open(
                access, "\n\n".join([self.prompt, *REPAIR_INSTRUCTIONS])
            )
            sessions.append(sid)
            repair_result = _ToolRoundResult()
            try:
                if result.reasoning_text:
                    yield "reasoning", "\n\n"
                async for event in self._execute_tool_round(
                    access,
                    sid,
                    repair_stack,
                    repair_resp,
                    result.reasoning_text,
                    ctx,
                    repair_result,
                ):
                    yield event
            finally:
                await repair_stack.aclose()
            result = repair_result
            end = result.end or {}
            if end.get("error"):
                yield "end", end
                return
            if DeepSeekToolCallParser.has_malformed_markup(result.content_text):
                yield (
                    "end",
                    {
                        "error": "DeepSeek emitted an invalid tool call after repair.",
                        "code": "invalid_tool_call",
                    },
                )
                return

        if result.content_text:
            yield "content", result.content_text
        if result.calls:
            yield "tool_calls", result.calls
            end["finish_reason"] = "tool_calls"
        yield "end", end

    async def run(self) -> AsyncGenerator[ChatEvent]:
        """Run the request asynchronously and yield normalized lifecycle, delta, and end events."""
        client = self.client
        images = await ImageLoader.load_all(self.messages)

        async def start() -> tuple[str, str, AsyncExitStack, httpx.Response]:
            access = await client.access_token()
            if self.model_type not in await client.enabled_model_types(access):
                self.app.note_fallback(self.model_type)
                self.model_type = "default"
            uploaded = (
                await client.upload_images(access, images, self.model_type, self.thinking)
                if images
                else []
            )
            self.ref_file_ids = list(dict.fromkeys(self.extra_file_ids + uploaded))
            self.prompt = self.build_prompt(bool(images))
            sid, stream_stack, resp = await self._open(access, self.prompt)
            return access, sid, stream_stack, resp

        access, sid, stream_stack, resp = await self.app.with_auth_retry(
            lambda: RetryPolicy.execute(start)
        )
        sessions = [sid]
        try:
            yield "start", None
            if self.tool_ctx is None:
                parser = DeepSeekStreamParser()
                cites = CitationFormatter(self.citation_mode)
                async for event in self._run_plain_stream(
                    access, sid, stream_stack, resp, parser, cites
                ):
                    yield event
            else:
                async for event in self._run_tool_stream(
                    access, sid, stream_stack, resp, sessions, self.tool_ctx
                ):
                    yield event
        except UpstreamError as exc:
            error_type = (
                "invalid_request_error" if exc.code == "context_length_exceeded" else exc.error_type
            )
            yield (
                "end",
                {
                    "error": str(exc),
                    "code": exc.code or exc.error_type,
                    "type": error_type,
                    "status": exc.status,
                },
            )
        finally:
            await stream_stack.aclose()
            for session_id in sessions:
                client.delete_session_async(access, session_id)


retry_transient = RetryPolicy.execute
