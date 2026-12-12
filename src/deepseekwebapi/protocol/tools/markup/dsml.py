"""DeepSeek DSML markup parsing and normalization."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, ClassVar

from ....core.jsonutils import JsCodec
from ..context import ToolNameMatcher
from .tags import TagToken, ToolTagParser

_DSML_PIPE = "[\uff5c|]"
_DSML_MARK = f"{_DSML_PIPE}{{2}}DSML{_DSML_PIPE}{{2}}"
_DSML_LITERAL = "\uff5c\uff5cDSML\uff5c\uff5c"
_DSML_PREFIX = rf"(?:{_DSML_LITERAL}|\|DSML\|)"


@dataclass(slots=True)
class DsmlCall:
    """Parsed DSML tool invocation span and arguments."""

    start: int
    end: int
    name: str
    args: dict[str, Any]


class DsmlMarkupParser:
    """Handles DSML <invoke>/<parameter>/<calls> markup parsing and normalization."""

    PARAM_RE = re.compile(
        rf"<{_DSML_PREFIX}\s*parameter\s+name=[\"']([^\"']+)[\"'][^>]*>([\s\S]*?)"
        rf"(?:</?{_DSML_PREFIX}\s*parameter\s*>"
        rf"|(?=<{_DSML_PREFIX}\s*parameter\s+name=|</{_DSML_PREFIX}\s*invoke\s*>))"
    )
    INVOKE_NAMED_RE = re.compile(
        rf"<(?P<dsml>{_DSML_LITERAL}|\|DSML\|)\s*invoke\s+name=[\"']([^\"']+)[\"']\s*>"
        r"([\s\S]*?)</(?P=dsml)\s*invoke\s*>"
    )
    CALLS_TAG_RE = re.compile(rf"</?{_DSML_PREFIX}\s*calls\s*>")

    HAS_DSML_RE = re.compile(rf"</?{_DSML_MARK}\s*(?:calls|invoke|parameter)\b", re.I)
    ANY_TAG_RE = re.compile(
        rf"</?{_DSML_MARK}\s*(?:calls|invoke|parameter)\b[^>]*>"
        rf"|<{_DSML_MARK}\s*/\s*(?:calls|invoke|parameter)\s*>",
        re.I,
    )
    _KIND_RES: ClassVar[dict[str, re.Pattern[str]]] = {
        kind: re.compile(
            rf"(?:</?{_DSML_MARK}\s*{kind}\b([^>]*)>|<{_DSML_MARK}\s*/\s*{kind}\s*>)",
            re.I,
        )
        for kind in ("invoke", "parameter")
    }
    _CALLS_BLOCK_RE = re.compile(
        rf"<{_DSML_MARK}\s*calls\s*>([\s\S]*?)"
        rf"(?:</{_DSML_MARK}\s*calls\s*>|<{_DSML_MARK}\s*/\s*calls\s*>)",
        re.I,
    )
    _CALLS_CLOSE_RE = re.compile(
        rf"(?:</{_DSML_MARK}\s*calls\s*>|<{_DSML_MARK}\s*/\s*calls\s*>)\s*\Z",
        re.I,
    )
    _INVOKE_OPEN_RE = re.compile(
        rf"<{_DSML_PIPE}{{1,2}}DSML{_DSML_PIPE}{{1,2}}\s+(calls|invoke|parameter)([^>]*)>",
        re.I,
    )
    _INVOKE_CLOSE_RE = re.compile(
        rf"</{_DSML_PIPE}{{1,2}}DSML{_DSML_PIPE}{{1,2}}\s+(calls|invoke|parameter)\s*>",
        re.I,
    )
    DISCLAIMER_RE = re.compile(r"\s*This response is AI-generated, for reference only\.\s*\Z", re.I)

    @classmethod
    def normalize_tool_calls(cls, text: str) -> str:
        """Convert named DSML invoke blocks into canonical <tool> JSON blocks."""

        def replace(match: re.Match[str]) -> str:
            name, body = match.group(2), match.group(3)
            parameters: dict[str, Any] = {}
            for param in cls.PARAM_RE.finditer(body):
                raw = JsCodec.trim(param.group(2))
                try:
                    parameters[param.group(1)] = JsCodec.parse_strict(raw)
                except ValueError, RecursionError:
                    parameters[param.group(1)] = raw
            if not parameters:
                parsed = JsCodec.parse_or_none(JsCodec.trim(body) or "{}")
                if isinstance(parsed, dict):
                    parameters.update(parsed)
            payload = (
                f'{{"name":{JsCodec.stringify(name)},"arguments":{JsCodec.stringify(parameters)}}}'
            )
            return f"<tool>{payload}</tool>"

        return cls.CALLS_TAG_RE.sub("", cls.INVOKE_NAMED_RE.sub(replace, text))

    @classmethod
    def _collect_tags(cls, source: str, kind: str, base: int) -> list[TagToken]:
        return [
            TagToken(base + m.start(), base + m.end(), attrs=m.group(1) or "")
            for m in cls._KIND_RES[kind].finditer(source)
        ]

    @classmethod
    def _build_call(
        cls,
        open_tag: TagToken,
        close_tag: TagToken | None,
        text: str,
        text_end: int,
        requested: list[tuple[str, str]],
    ) -> DsmlCall | None:
        raw_name = ToolTagParser.get_attr(open_tag.attrs, "name")
        if not raw_name:
            return None
        inner_end = close_tag.start if close_tag else text_end
        ptags = cls._collect_tags(text[open_tag.end : inner_end], "parameter", open_tag.end)
        args: dict[str, Any] = {}
        consumed_end = open_tag.end
        for k, p_open in enumerate(ptags):
            p_name = ToolTagParser.get_attr(p_open.attrs, "name")
            if not p_name:
                continue
            p_close = ptags[k + 1] if k + 1 < len(ptags) else None
            raw_body = JsCodec.trim(text[p_open.end : p_close.start if p_close else inner_end])
            if raw_body != "":
                args[p_name] = raw_body
            else:
                content = ToolTagParser.get_attr(p_open.attrs, "content")
                args[p_name] = content if content is not None else ""
            consumed_end = p_close.end if p_close else inner_end
        if not any(v != "" for v in args.values()):
            return None
        name = ToolNameMatcher.resolve(raw_name, requested) or raw_name
        return DsmlCall(open_tag.start, close_tag.end if close_tag else consumed_end, name, args)

    @classmethod
    def parse_blocks(
        cls, text: str, requested: list[tuple[str, str]]
    ) -> tuple[list[DsmlCall], list[tuple[int, int]]]:
        """Parse DSML call blocks and return extracted calls plus envelope ranges to strip."""
        calls: list[DsmlCall] = []
        strip: list[tuple[int, int]] = []
        envelopes: list[tuple[int, int]] = []

        def take(tags: list[TagToken], text_end: int) -> None:
            i = 0
            while i < len(tags):
                if not ToolTagParser.get_attr(tags[i].attrs, "name"):
                    i += 1
                    continue
                nxt = tags[i + 1] if i + 1 < len(tags) else None
                call = cls._build_call(tags[i], nxt, text, text_end, requested)
                if call:
                    calls.append(call)
                i += 2 if nxt else 1

        for match in cls._CALLS_BLOCK_RE.finditer(text):
            envelopes.append((match.start(), match.end()))
            body = match.group(1)
            whole = match.group(0)
            body_base = match.start() + whole.index(body)
            close = cls._CALLS_CLOSE_RE.search(whole)
            strip.append((match.start(), body_base))
            strip.append((match.start() + (close.start() if close else len(whole)), match.end()))
            take(cls._collect_tags(body, "invoke", body_base), body_base + len(body))
        root = [
            t
            for t in cls._collect_tags(text, "invoke", 0)
            if not any(t.start >= s and t.end <= e for s, e in envelopes)
        ]
        take(root, len(text))
        calls.sort(key=lambda c: c.start)
        return calls, strip

    @classmethod
    def _normalize_invoke_markup(cls, text: str) -> str:
        if "DSML" not in text:
            return text

        def opener(match: re.Match[str]) -> str:
            tag = match.group(1).lower()
            if tag == "calls":
                return ""
            name = ToolTagParser.get_attr(match.group(2), "name")
            name_attr = f' name="{name}"' if name is not None else ""
            return f"<tool{name_attr}>" if tag == "invoke" else f"<parameter{name_attr}>"

        def closer(match: re.Match[str]) -> str:
            tag = match.group(1).lower()
            return "" if tag == "calls" else "</tool>" if tag == "invoke" else "</parameter>"

        return cls._INVOKE_CLOSE_RE.sub(closer, cls._INVOKE_OPEN_RE.sub(opener, text))

    @classmethod
    def normalize_deepseek_markup(cls, text: str) -> str:
        """Normalize DSML and malformed XML tool markup into <tool>/<parameter> tags."""
        text = cls._normalize_invoke_markup(text)
        if (
            re.search(rf"{_DSML_PIPE}{{1,2}}DSML{_DSML_PIPE}{{1,2}}", text, re.I)
            or re.search(r"<parameter\b", text, re.I)
            or re.search(
                r"</(?:parameter|invoke|arguments|calls|tool_calls|function_calls)>", text, re.I
            )
            or "This response is AI-generated, for reference only." in text
        ):
            text = cls.DISCLAIMER_RE.sub("", text, count=1)
            text = re.sub(
                rf"</?{_DSML_PIPE}{{1,2}}DSML{_DSML_PIPE}{{1,2}}\s*"
                r"(?:calls|tool_calls|function_calls)>",
                "",
                text,
                flags=re.I,
            )
            text = re.sub(
                rf"<(/?)(?:{_DSML_PIPE}{{1,2}}DSML{_DSML_PIPE}{{1,2}}\s*)?invoke\b",
                r"<\1tool",
                text,
                flags=re.I,
            )
            text = re.sub(
                rf"<(/?)(?:{_DSML_PIPE}{{1,2}}DSML{_DSML_PIPE}{{1,2}}\s*)?parameter\b",
                r"<\1parameter",
                text,
                flags=re.I,
            )
            text = re.sub(
                r"(}\s*)</(?:parameter|invoke|calls|tool_calls|function_calls)>",
                r"\1",
                text,
                flags=re.I,
            )
            if re.search(r"<parameter\b", text, re.I) and not re.search(r"<tool\b", text, re.I):
                text = re.sub(
                    r"((?:<parameter\b[\s\S]*?</parameter>\s*)+)",
                    r"<tool>\1</tool>",
                    text,
                    flags=re.I,
                )
        return text
