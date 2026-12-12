"""Top-level DeepSeek reply parser producing OpenAI tool_calls."""

from __future__ import annotations

import re
from typing import Any

from ...core.jsonutils import JsCodec
from .context import ToolContext, ToolNameMatcher
from .jsonish import LooseJsonParser
from .markup.dsml import DsmlMarkupParser
from .markup.native import NativeToolCallParser
from .markup.tags import TagToken, ToolTagParser
from .schema import JsonSchemaValidator


class DeepSeekToolCallParser:
    """Extracts, validates, and strips tool call blocks from DeepSeek assistant replies."""

    _MALFORMED_DSML_RE = re.compile(
        r"</?(?:\uff5c\uff5c|\|\|?)DSML(?:\uff5c\uff5c|\|\|?)\s*(?:calls|invoke|parameter)\b",
        re.I,
    )
    _MALFORMED_TOOL_RE = re.compile(r"</?(?:tool|tool_call)(?::|\s|>)", re.I)
    _HAS_TAG_BLOCK_RE = re.compile(r"<tool\b|<tool:")

    @staticmethod
    def parse_canonical(
        text: object, id_seed: str, ctx: ToolContext
    ) -> tuple[Any, list[dict[str, Any]] | None]:
        """Parse canonical <tool> and <tool_call> JSON blocks without promoting bare JSON."""
        normalized = DsmlMarkupParser.normalize_tool_calls(text) if isinstance(text, str) else text
        if not isinstance(normalized, str) or (
            "<tool>" not in normalized and "<tool_call" not in normalized
        ):
            return (text if text is not None else ""), None
        tool_blocks = ToolTagParser.find_blocks(
            normalized, ToolTagParser.TOOL_OPEN_RE, ToolTagParser.TOOL_CLOSE_RE
        )
        call_blocks = ToolTagParser.find_blocks(
            normalized, ToolTagParser.TOOL_CALL_OPEN_RE, ToolTagParser.TOOL_CALL_CLOSE_RE
        )
        candidates = sorted(tool_blocks + call_blocks, key=lambda block: block[0])
        tool_calls: list[dict[str, Any]] = []
        accepted: list[tuple[int, int]] = []
        for start, end, inner in candidates:
            parsed = LooseJsonParser.parse_object(JsCodec.trim(inner))
            if parsed is None:
                continue
            emitted = None
            if isinstance(parsed.get("name"), str):
                emitted = parsed["name"]
            elif isinstance(parsed.get("command"), str):
                emitted = parsed["command"]
            if not emitted:
                continue
            if ctx.nonce and "_nonce" in parsed and parsed["_nonce"] != ctx.nonce:
                continue
            name = ToolNameMatcher.resolve(emitted, ctx.requested) or emitted
            tool_calls.append(
                {
                    "id": f"{id_seed}_{len(tool_calls)}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": LooseJsonParser.to_arguments_string(
                            parsed.get("arguments", LooseJsonParser.MISSING)
                        ),
                    },
                }
            )
            accepted.append((start, end))
        if not tool_calls:
            return text, None
        return LooseJsonParser.strip_ranges(normalized, accepted), tool_calls

    @staticmethod
    def _finalize_calls(
        raw_text: str,
        parsed: tuple[Any, Any],
        ctx: ToolContext,
        *,
        validate_unbound: bool,
    ) -> tuple[Any, Any]:
        content, calls = parsed
        if not calls:
            return parsed
        cleaned: list[dict[str, Any]] = []
        for call in calls:
            args = LooseJsonParser.parse_object(call["function"]["arguments"])
            if args is None:
                return raw_text, None
            has_nonce = "_nonce" in args
            if not has_nonce and not validate_unbound:
                cleaned.append(call)
                continue
            if has_nonce and args["_nonce"] != ctx.nonce:
                return raw_text, None
            clean = {k: v for k, v in args.items() if k != "_nonce"}
            if not JsonSchemaValidator.validate_tool_arguments(
                ctx.tools, call["function"]["name"], clean
            ):
                return raw_text, None
            cleaned.append(
                {**call, "function": {**call["function"], "arguments": JsCodec.stringify(clean)}}
            )
        return content, cleaned

    @classmethod
    def finalize_bound_calls(
        cls, raw_text: str, parsed: tuple[Any, Any], ctx: ToolContext
    ) -> tuple[Any, Any]:
        """Verify nonce and schema on calls whose arguments include _nonce."""
        return cls._finalize_calls(raw_text, parsed, ctx, validate_unbound=False)

    @classmethod
    def finalize_parsed_calls(
        cls, raw_text: str, parsed: tuple[Any, Any], ctx: ToolContext
    ) -> tuple[Any, Any]:
        """Verify nonce (if present) and schema on all parsed calls."""
        return cls._finalize_calls(raw_text, parsed, ctx, validate_unbound=True)

    @classmethod
    def has_malformed_markup(cls, text: object) -> bool:
        """Return True when residual tool or DSML markup remains in text."""
        if not isinstance(text, str) or not JsCodec.trim(text):
            return False
        return bool(cls._MALFORMED_DSML_RE.search(text) or cls._MALFORMED_TOOL_RE.search(text))

    @classmethod
    def has_malformed_intent(cls, text: object, ctx: ToolContext) -> bool:
        """Return True when text expresses tool intent that failed safe parsing."""
        if cls.has_malformed_markup(text):
            return True
        if not isinstance(text, str) or not JsCodec.trim(text):
            return False
        parsed = LooseJsonParser.parse_object(text)
        if parsed is None or "arguments" not in parsed:
            return False
        emitted = next(
            (v for v in (parsed.get("name"), parsed.get("command")) if isinstance(v, str) and v),
            None,
        )
        return bool(emitted) and bool(ToolNameMatcher.resolve(emitted, ctx.requested))

    @staticmethod
    def _extract_tag_calls(
        text: str,
        tokens: list[TagToken],
        ctx: ToolContext,
    ) -> list[tuple[int, int, tuple[str, str]]]:
        schema_map = ToolTagParser.build_schema_param_map(ctx.tools)
        blocks = ToolTagParser.pair_blocks(tokens, len(text))
        leaves = [
            b
            for b in blocks
            if not any(
                o is not b and o.open.start >= b.inner_start and o.close.end <= b.inner_end
                for o in blocks
            )
        ]
        found: list[tuple[int, int, tuple[str, str]]] = []
        for block in sorted(leaves, key=lambda b: b.open.start):
            tag_name = (
                block.open.suffix
                or ToolTagParser.get_attr(block.open.attrs, "name")
                or ToolTagParser.get_attr(block.open.attrs, "id")
                or ""
            )
            inner = DsmlMarkupParser.ANY_TAG_RE.sub("", text[block.inner_start : block.inner_end])
            call = ToolTagParser.extract_call(tag_name, inner, ctx.requested, schema_map)
            if not call:
                continue
            if ctx.nonce:
                parsed = LooseJsonParser.parse_object(inner)
                if (
                    parsed is not None
                    and isinstance(parsed.get("name"), str)
                    and "_nonce" in parsed
                    and parsed["_nonce"] != ctx.nonce
                ):
                    continue
            found.append((block.open.start, block.close.end, call))
        return found

    @classmethod
    def parse(
        cls, text: object, id_seed: str, ctx: ToolContext
    ) -> tuple[Any, list[dict[str, Any]] | None]:
        """Parse DeepSeek reply text into (stripped_content, tool_calls_or_none)."""
        if not isinstance(text, str) or text == "":
            return (text if isinstance(text, str) else ""), None
        text = DsmlMarkupParser.DISCLAIMER_RE.sub("", text, count=1)
        dsml_parsed = (
            DsmlMarkupParser.parse_blocks(text, ctx.requested)
            if DsmlMarkupParser.HAS_DSML_RE.search(text)
            else None
        )
        dsml = dsml_parsed if dsml_parsed and dsml_parsed[0] else None
        if dsml is None:
            has_tag_block = bool(cls._HAS_TAG_BLOCK_RE.search(text))

            def claims(calls: Any) -> bool:
                return bool(calls) or not has_tag_block

            content, calls, recognized = NativeToolCallParser.parse_full_width_dsml_calls(
                text, id_seed, ctx
            )
            if recognized and claims(calls):
                return cls.finalize_parsed_calls(text, (content, calls), ctx)
            content, calls, recognized = NativeToolCallParser.parse_native_calls(text, id_seed, ctx)
            if recognized and claims(calls):
                return cls.finalize_parsed_calls(text, (content, calls), ctx)
            text = DsmlMarkupParser.normalize_deepseek_markup(text)

        tokens = ToolTagParser.tokenize(text)
        if not tokens and dsml is None:
            return cls.finalize_parsed_calls(text, cls.parse_canonical(text, id_seed, ctx), ctx)

        found = cls._extract_tag_calls(text, tokens, ctx)
        dsml_strip: list[tuple[int, int]] = []
        if dsml is not None:
            dsml_strip = dsml[1]
            for d in dsml[0]:
                found.append(
                    (d.start, d.end, (d.name, LooseJsonParser.to_arguments_string(d.args)))
                )
        if not found:
            return text, None

        found.sort(key=lambda f: f[0])
        tool_calls: list[dict[str, Any]] = []
        accepted: list[tuple[int, int]] = []
        for start, end, (name, arguments) in found:
            tool_calls.append(
                {
                    "id": f"{id_seed}_{len(tool_calls)}",
                    "type": "function",
                    "function": {"name": name, "arguments": arguments},
                }
            )
            accepted.append((start, end))

        def within(tag: TagToken) -> bool:
            return any(tag.start >= s and tag.end <= e for s, e in accepted)

        ranges = accepted + list(dsml_strip) + [(t.start, t.end) for t in tokens if not within(t)]
        content = LooseJsonParser.strip_ranges(text, ranges)
        if tool_calls:
            content = re.sub(
                r"<parameter\b[^>]*>[\s\S]*?(?:</parameter>|\Z)", "", content, flags=re.I
            )
            content = re.sub(
                r"</?(?:parameter|invoke|tool|calls|tool_calls|function_calls)\b[^>]*>",
                "",
                content,
                flags=re.I,
            )
            content = JsCodec.trim(re.sub(r"\n{3,}", "\n\n", content))
        return cls.finalize_bound_calls(text, (content, tool_calls), ctx)


parse_tool_calls_from_text = DeepSeekToolCallParser.parse_canonical
finalize_bound_calls = DeepSeekToolCallParser.finalize_bound_calls
finalize_parsed_tool_calls = DeepSeekToolCallParser.finalize_parsed_calls
has_malformed_deepseek_tool_markup = DeepSeekToolCallParser.has_malformed_markup
has_malformed_deepseek_tool_intent = DeepSeekToolCallParser.has_malformed_intent
parse_deepseek_tool_calls = DeepSeekToolCallParser.parse
