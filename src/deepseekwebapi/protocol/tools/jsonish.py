"""Loose JSON parsing and text range stripping for model output."""

from __future__ import annotations

import re
from typing import Any, ClassVar

from ...core.jsonutils import JsCodec

_MISSING = object()


class LooseJsonParser:
    """Parses relaxed JSON objects emitted by LLMs and normalizes tool arguments."""

    MISSING = _MISSING
    _FENCE_START_RE = re.compile(r"^```(?:json|javascript|js|python)?\s*", re.I)
    _FENCE_END_RE = re.compile(r"\s*```\Z", re.I)
    _UNQUOTED_KEY_RE = re.compile(r"([{,]\s*)([A-Za-z_][A-Za-z0-9_-]*)(\s*:)")
    _TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
    _MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
    _PYTHON_LITERALS: ClassVar[dict[str, str]] = {"True": "true", "False": "false", "None": "null"}

    @classmethod
    def _strip_code_fence(cls, value: str) -> str:
        text = JsCodec.trim(value)
        text = cls._FENCE_START_RE.sub("", text, count=1)
        text = cls._FENCE_END_RE.sub("", text, count=1)
        return JsCodec.trim(text)

    @staticmethod
    def _convert_single_quoted_strings(value: str) -> str:
        result: list[str] = []
        in_single = False
        in_double = False
        escaped = False
        for ch in value:
            if escaped:
                result.append('\\"' if ch == '"' and in_single else ch)
                escaped = False
                continue
            if ch == "\\":
                result.append(ch)
                escaped = True
                continue
            if ch == '"':
                if in_single:
                    result.append('\\"')
                else:
                    in_double = not in_double
                    result.append(ch)
                continue
            if ch == "'" and not in_double:
                in_single = not in_single
                result.append('"')
                continue
            result.append(ch)
        return "".join(result)

    @classmethod
    def _replace_python_literals(cls, value: str) -> str:
        result: list[str] = []
        token: list[str] = []
        in_string = False
        escaped = False

        def flush() -> None:
            word = "".join(token)
            result.append(cls._PYTHON_LITERALS.get(word, word))
            token.clear()

        for ch in value:
            if escaped:
                if token:
                    flush()
                result.append(ch)
                escaped = False
                continue
            if ch == "\\":
                if token:
                    flush()
                result.append(ch)
                escaped = in_string
                continue
            if ch == '"':
                if token:
                    flush()
                in_string = not in_string
                result.append(ch)
                continue
            if not in_string and ("A" <= ch <= "Z" or "a" <= ch <= "z"):
                token.append(ch)
                continue
            if token:
                flush()
            result.append(ch)
        if token:
            flush()
        return "".join(result)

    @classmethod
    def _normalize_loose_json(cls, value: str) -> str:
        text = cls._replace_python_literals(cls._convert_single_quoted_strings(value))
        text = cls._UNQUOTED_KEY_RE.sub(r'\1"\2"\3', text)
        return cls._TRAILING_COMMA_RE.sub(r"\1", text)

    @classmethod
    def parse_object(cls, raw: object) -> dict[str, Any] | None:
        """Parse a JSON object, tolerating fences, single quotes, Python literals, and commas."""
        if not isinstance(raw, str):
            return None
        trimmed = cls._strip_code_fence(raw)
        for candidate in (trimmed, cls._normalize_loose_json(trimmed)):
            try:
                parsed = JsCodec.parse_strict(candidate)
            except ValueError, RecursionError:
                continue
            return parsed if isinstance(parsed, dict) else None
        return None

    @classmethod
    def strip_ranges(cls, text: str, ranges: list[tuple[int, int]]) -> str:
        """Remove merged character ranges from text and collapse blank lines."""
        merged: list[list[int]] = []
        for start, end in sorted(ranges, key=lambda r: r[0]):
            if merged and start < merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], end)
            else:
                merged.append([start, end])
        content = text
        for start, end in reversed(merged):
            line_start = content.rfind("\n", 0, start) + 1
            next_break = content.find("\n", end)
            line_end = len(content) if next_break == -1 else next_break
            whole_line = (
                JsCodec.trim(content[line_start:start]) == ""
                and JsCodec.trim(content[end:line_end]) == ""
            )
            cut_start = line_start if whole_line else start
            cut_end = (next_break + 1 if next_break != -1 else line_end) if whole_line else end
            content = content[:cut_start] + content[cut_end:]
        return JsCodec.trim(cls._MULTI_NEWLINE_RE.sub("\n\n", content))

    @classmethod
    def to_arguments_string(cls, value: Any = _MISSING) -> str:
        """Normalize a tool argument payload into a compact JSON string."""
        if value is _MISSING:
            return "{}"
        if isinstance(value, str):
            parsed = cls.parse_object(value)
            return JsCodec.stringify(parsed) if parsed is not None else value
        try:
            return JsCodec.stringify(value)
        except TypeError, ValueError:
            return "{}"


parse_loose_json_object = LooseJsonParser.parse_object
strip_ranges = LooseJsonParser.strip_ranges
to_arguments_string = LooseJsonParser.to_arguments_string
