"""Parsers for DeepSeek's native tool tokens and full-width DSML."""

from __future__ import annotations

import re
from typing import Any

from ....core.jsonutils import JsCodec
from ..context import ToolContext, ToolNameMatcher
from ..jsonish import LooseJsonParser
from ..schema import JsonSchemaValidator
from .dsml import DsmlMarkupParser
from .tags import ToolTagParser

_DSML_MARKER = r"(?:(?:\|DSML\|)|(?:\uff5c\uff5cDSML\uff5c\uff5c))"
_FW_BAR = "\uff5c"
_FW_SP = "\u2581"


class NativeToolCallParser:
    """Parses native DeepSeek tool-call tokens and nonce-bound full-width DSML."""

    _NATIVE_DSML_INVOKE_RE = re.compile(
        rf"<{_DSML_MARKER}invoke\b([^>]*)>([\s\S]*?)</{_DSML_MARKER}invoke\s*>",
        re.I,
    )
    _NATIVE_DSML_PARAMETER_RE = re.compile(
        rf"<{_DSML_MARKER}parameter\b([^>]*)>([\s\S]*?)"
        rf"(?:</{_DSML_MARKER}parameter\s*>|<{_DSML_MARKER}parameter\s*>)",
        re.I,
    )
    _NATIVE_DSML_TOKEN_RE = re.compile(
        rf"<{_DSML_MARKER}(?:calls|call|invoke|parameter)\b[^>]*>[\s\S]*?"
        rf"</{_DSML_MARKER}(?:calls|call|invoke|parameter)\s*>",
        re.I,
    )
    _NATIVE_TOOL_CALL_TOKEN_RE = re.compile(
        rf"(?:<\|tool_call_begin\|>|<{_FW_BAR}tool{_FW_SP}call{_FW_SP}begin{_FW_BAR}>)"
        r"[\s\n]*([^<\s]+)[\s\n]*"
        rf"(?:<\|tool_call_argument_begin\|>|<{_FW_BAR}tool{_FW_SP}call{_FW_SP}argument{_FW_SP}begin{_FW_BAR}>)"
        r"([\s\S]*?)"
        rf"(?:<\|tool_call_argument_end\|>|<{_FW_BAR}tool{_FW_SP}call{_FW_SP}argument{_FW_SP}end{_FW_BAR}>)"
        r"[\s\n]*"
        rf"(?:<\|tool_call_end\|>|<{_FW_BAR}tool{_FW_SP}call{_FW_SP}end{_FW_BAR}>)"
    )
    _NATIVE_DSML_WRAPPER_RE = re.compile(
        rf"<{_DSML_MARKER}calls\s*>[\s\S]*?</{_DSML_MARKER}calls\s*>",
        re.I,
    )
    _NATIVE_TOOL_PREFIX_RE = re.compile(
        rf"<(?:(?:\|tool_call_)|(?:{_FW_BAR}tool{_FW_SP}call{_FW_SP}))"
    )
    _FULL_WIDTH_PREFIX_RE = re.compile(r"<(?:(?:\uff5c\uff5cDSML\uff5c\uff5c)|(?:\|DSML\|))")

    @staticmethod
    def _normalize_native_arguments(
        args: dict[str, Any], name: str, tools: object
    ) -> dict[str, Any]:
        tool = ToolContext.find_tool_definition(tools, name)
        params = tool["function"].get("parameters") if tool else None
        properties = params.get("properties") if isinstance(params, dict) else None
        if not isinstance(properties, dict):
            return args
        for key, value in list(args.items()):
            prop = properties.get(key)
            if (
                isinstance(prop, dict)
                and prop.get("type") == "string"
                and not isinstance(value, str)
            ):
                args[key] = JsCodec.stringify(value)
        return args

    @classmethod
    def parse_native_calls(cls, text: str, id_seed: str, ctx: ToolContext) -> tuple[str, Any, bool]:
        """Parse DeepSeek native token or DSML invoke blocks."""
        calls: list[dict[str, Any]] = []
        ranges: list[tuple[int, int]] = []
        for match in cls._NATIVE_TOOL_CALL_TOKEN_RE.finditer(text):
            resolved = ToolNameMatcher.resolve(match.group(1), ctx.requested)
            parsed = JsCodec.parse_or_none(JsCodec.trim(match.group(2)))
            if not resolved or not isinstance(parsed, dict):
                continue
            args = cls._normalize_native_arguments(parsed, resolved, ctx.tools)
            calls.append(
                {
                    "id": f"{id_seed}_{len(calls)}",
                    "type": "function",
                    "function": {"name": resolved, "arguments": JsCodec.stringify(args)},
                }
            )
            ranges.append(match.span())
        for match in cls._NATIVE_DSML_INVOKE_RE.finditer(text):
            name = ToolTagParser.get_attr(match.group(1) or "", "name")
            resolved = ToolNameMatcher.resolve(name, ctx.requested) if name else None
            if not resolved:
                continue
            args: dict[str, Any] = {}
            found = False
            for param in cls._NATIVE_DSML_PARAMETER_RE.finditer(match.group(2)):
                param_name = ToolTagParser.get_attr(param.group(1) or "", "name")
                if not param_name:
                    continue
                raw = JsCodec.trim(param.group(2))
                value = JsCodec.parse_or_none(raw)
                args[param_name] = value if value is not None else raw
                found = True
            if not found and JsCodec.trim(match.group(2)):
                continue
            args = cls._normalize_native_arguments(args, resolved, ctx.tools)
            calls.append(
                {
                    "id": f"{id_seed}_{len(calls)}",
                    "type": "function",
                    "function": {"name": resolved, "arguments": JsCodec.stringify(args)},
                }
            )
            ranges.append(match.span())
        if calls:
            for wrapper in cls._NATIVE_DSML_WRAPPER_RE.finditer(text):
                if any(s >= wrapper.start() and e <= wrapper.end() for s, e in ranges):
                    ranges.append(wrapper.span())
        recognized = bool(cls._NATIVE_DSML_TOKEN_RE.search(text)) or bool(
            cls._NATIVE_TOOL_PREFIX_RE.search(text)
        )
        if not calls:
            return text, None, recognized
        return LooseJsonParser.strip_ranges(text, ranges), calls, recognized

    @staticmethod
    def _extract_full_width_args(body: str) -> dict[str, Any]:
        args: dict[str, Any] = {}
        for param in DsmlMarkupParser.PARAM_RE.finditer(body):
            raw = JsCodec.trim(param.group(2))
            value = JsCodec.parse_or_none(raw)
            args[param.group(1)] = value if value is not None else raw
        if args:
            return args
        parsed = JsCodec.parse_or_none(JsCodec.trim(body) or "{}")
        if isinstance(parsed, dict):
            args.update(parsed)
        return args

    @classmethod
    def parse_full_width_dsml_calls(
        cls, text: str, id_seed: str, ctx: ToolContext
    ) -> tuple[str, Any, bool]:
        """Parse nonce-bound and schema-validated full-width DSML tool invocations."""
        if not cls._FULL_WIDTH_PREFIX_RE.search(text):
            return text, None, False
        calls: list[dict[str, Any]] = []
        ranges: list[tuple[int, int]] = []
        saw_invoke = False
        rejected = False
        for match in DsmlMarkupParser.INVOKE_NAMED_RE.finditer(text):
            saw_invoke = True
            resolved = ToolNameMatcher.resolve(match.group(2), ctx.requested)
            if not ctx.nonce or not resolved:
                rejected = True
                continue
            parsed_args = cls._extract_full_width_args(match.group(3))
            raw_nested = parsed_args.get("arguments")
            nested = raw_nested if isinstance(raw_nested, dict) else None
            emitted_nonce = parsed_args.get("_nonce")
            if emitted_nonce is None and nested is not None:
                emitted_nonce = nested.get("_nonce")
            if emitted_nonce != ctx.nonce:
                rejected = True
                continue
            if nested is not None:
                args = {k: v for k, v in nested.items() if k != "_nonce"}
            else:
                args = {k: v for k, v in parsed_args.items() if k not in ("_nonce", "name")}
            if not JsonSchemaValidator.validate_tool_arguments(ctx.tools, resolved, args):
                rejected = True
                continue
            calls.append(
                {
                    "id": f"{id_seed}_{len(calls)}",
                    "type": "function",
                    "function": {"name": resolved, "arguments": JsCodec.stringify(args)},
                }
            )
            ranges.append(match.span())
        if rejected or not calls:
            return text, None, saw_invoke
        for envelope in DsmlMarkupParser.CALLS_TAG_RE.finditer(text):
            ranges.append(envelope.span())
        return LooseJsonParser.strip_ranges(text, ranges), calls, True
