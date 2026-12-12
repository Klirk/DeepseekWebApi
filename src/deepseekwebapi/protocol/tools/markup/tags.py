"""Generic <tool> and <tool_call> tag tokenization and call extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ....core.jsonutils import JsCodec
from ..context import ToolNameMatcher
from ..jsonish import LooseJsonParser


@dataclass(slots=True)
class TagToken:
    """Represents an opening or closing tool tag inside model output."""

    start: int
    end: int
    closing: bool = False
    suffix: str = ""
    attrs: str = ""


@dataclass(slots=True)
class TagBlock:
    """Paired opening and closing tool tags with inner content bounds."""

    open: TagToken
    close: TagToken
    inner_start: int
    inner_end: int


class ToolTagParser:
    """Tokenizer, tag-pairer, and argument extractor for <tool>/<tool_call> blocks."""

    TOOL_OPEN_RE = re.compile(r"<tool>")
    TOOL_CLOSE_RE = re.compile(r"</tool>")
    TOOL_CALL_OPEN_RE = re.compile(r"<tool_call(?:\s[^<>]*)?>")
    TOOL_CALL_CLOSE_RE = re.compile(r"</tool_call>")

    _TAG_TOKEN_RE = re.compile(r"<(/?)(?:tool_call|tool)(:[A-Za-z0-9_.+-]+)?((?:\s[^>]*)?)/?>")
    _PARAM_TAG_RE = re.compile(
        r"<parameter\b([^>]*?)/?>(?:((?:(?!<parameter\b)[\s\S])*?)</parameter>)?", re.I
    )

    @staticmethod
    def find_blocks(
        text: str, open_re: re.Pattern[str], close_re: re.Pattern[str]
    ) -> list[tuple[int, int, str]]:
        """Scan forward once to return (start, end, inner) for matched open/close pairs."""
        blocks: list[tuple[int, int, str]] = []
        position = 0
        while True:
            opening = open_re.search(text, position)
            if not opening:
                break
            closing = close_re.search(text, opening.end())
            if not closing:
                break
            blocks.append((opening.start(), closing.end(), text[opening.end() : closing.start()]))
            position = closing.end()
        return blocks

    @classmethod
    def tokenize(cls, text: str) -> list[TagToken]:
        """Find all <tool> and <tool_call> opening/closing tags in text."""
        return [
            TagToken(
                m.start(),
                m.end(),
                m.group(1) == "/",
                m.group(2)[1:] if m.group(2) else "",
                m.group(3) or "",
            )
            for m in cls._TAG_TOKEN_RE.finditer(text)
        ]

    @staticmethod
    def pair_blocks(tokens: list[TagToken], text_len: int) -> list[TagBlock]:
        """Pair closing tags with nearest unmatched openings, closing unclosed ones at EOF."""
        blocks: list[TagBlock] = []
        stack: list[TagToken] = []
        for token in tokens:
            if not token.closing:
                stack.append(token)
                continue
            if not stack:
                continue
            opening = stack.pop()
            blocks.append(TagBlock(opening, token, opening.end, token.start))
        for opening in stack:
            blocks.append(
                TagBlock(opening, TagToken(text_len, text_len, True), opening.end, text_len)
            )
        return blocks

    @staticmethod
    def get_attr(attrs: str, name: str) -> str | None:
        """Read a quoted XML-like attribute value, respecting escaped quotes."""
        match = re.search(r"\b" + re.escape(name) + r"\s*=\s*(\"|')", attrs)
        if not match:
            return None
        quote = match.group(1)
        j = match.end()
        out: list[str] = []
        while j < len(attrs):
            ch = attrs[j]
            if ch == "\\":
                out.append(attrs[j + 1] if j + 1 < len(attrs) else "")
                j += 2
                continue
            if ch == quote:
                break
            out.append(ch)
            j += 1
        return "".join(out)

    @staticmethod
    def get_xml_child(inner: str, tag: str) -> str | None:
        """Return trimmed inner text of the first <tag>...</tag> element."""
        match = re.search(rf"<{tag}\b[^>]*>([\s\S]*?)</{tag}>", inner, re.I)
        return JsCodec.trim(match.group(1)) if match else None

    @classmethod
    def build_args_from_parameters(cls, inner: str) -> dict[str, Any] | None:
        """Extract key-value pairs from <parameter name="...">...</parameter> tags."""
        out: dict[str, Any] = {}
        for match in cls._PARAM_TAG_RE.finditer(inner):
            attrs, body = match.group(1) or "", match.group(2)
            name = cls.get_attr(attrs, "name")
            if not name:
                continue
            value = cls.get_attr(attrs, "content")
            out[name] = (
                value if value is not None else (JsCodec.trim(body) if body is not None else "")
            )
        return out or None

    @staticmethod
    def build_schema_param_map(tools: Any) -> dict[str, set[str]]:
        """Map each tool name to its declared parameter property names."""
        result: dict[str, set[str]] = {}
        for tool in tools if isinstance(tools, list) else []:
            fn = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(fn, dict) or not fn.get("name"):
                continue
            params = fn.get("parameters")
            props = params.get("properties") if isinstance(params, dict) else None
            result[fn["name"]] = set(props.keys()) if isinstance(props, dict) else set()
        return result

    @staticmethod
    def salvage_leading_json_object(text: str) -> str | None:
        """Extract the first balanced {...} JSON object from text."""
        start = text.find("{")
        if start == -1:
            return None
        depth = 0
        quote = ""
        escaped = False
        for i in range(start, len(text)):
            ch = text[i]
            if escaped:
                escaped = False
                continue
            if quote:
                if ch == "\\":
                    escaped = True
                elif ch == quote:
                    quote = ""
                continue
            if ch in ('"', "'"):
                quote = ch
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]
        return None

    @staticmethod
    def _as_string(value: Any) -> str | None:
        return value if isinstance(value, str) and value else None

    @classmethod
    def extract_call(
        cls,
        tag_name: str,
        inner_raw: str,
        requested: list[tuple[str, str]],
        schema_map: dict[str, set[str]],
    ) -> tuple[str, str] | None:
        """Convert one tool tag block into (tool_name, json_arguments) or None."""
        inner = JsCodec.trim(inner_raw)
        name_child = cls.get_xml_child(inner, "name")
        args_child = cls.get_xml_child(inner, "arguments")
        if args_child is None:
            args_child = cls.get_xml_child(inner, "parameters")
        param_obj = None if args_child else cls.build_args_from_parameters(inner)
        has_xml = bool(name_child) or bool(args_child) or bool(param_obj)

        obj = None if has_xml else LooseJsonParser.parse_object(inner)
        if obj is None and not has_xml:
            salvaged = cls.salvage_leading_json_object(inner)
            if salvaged:
                obj = LooseJsonParser.parse_object(salvaged)
        json_name = (
            (cls._as_string(obj.get("name")) or cls._as_string(obj.get("type")))
            if obj is not None
            else None
        )

        child_resolved = ToolNameMatcher.resolve(name_child, requested) if name_child else None
        json_resolved = ToolNameMatcher.resolve(json_name, requested) if json_name else None
        tag_resolved = ToolNameMatcher.resolve(tag_name, requested) if tag_name else None

        name, name_from_tag = None, False
        for value, from_tag in (
            (child_resolved, False),
            (json_resolved, False),
            (tag_resolved, True),
            (name_child, False),
            (json_name, False),
            (tag_name, True),
        ):
            if not name and value:
                name, name_from_tag = value, from_tag

        if not name and not tag_name and obj is not None:
            command = cls._as_string(obj.get("command"))
            resolved = ToolNameMatcher.resolve(command, requested) if command else None
            if resolved:
                name, name_from_tag = resolved, False

        if not name and param_obj and schema_map:
            keys = list(param_obj.keys())
            if keys:
                candidates = [
                    tool
                    for tool, props in schema_map.items()
                    if props and all(k in props for k in keys)
                ]
                if len(candidates) == 1:
                    name, name_from_tag = candidates[0], False

        if not name:
            return None

        if args_child:
            parsed_args = LooseJsonParser.parse_object(args_child)
            args_value: Any = parsed_args if parsed_args is not None else args_child
        elif param_obj:
            args_value = param_obj
        elif obj is not None:
            if "arguments" in obj:
                args_value = obj["arguments"]
            elif "params" in obj:
                args_value = obj["params"]
            elif name_from_tag:
                args_value = obj
            else:
                args_value = {
                    k: v
                    for k, v in obj.items()
                    if k not in ("name", "type", "id", "command", "arguments", "params")
                }
        else:
            args_value = {}
        return name, LooseJsonParser.to_arguments_string(args_value)
