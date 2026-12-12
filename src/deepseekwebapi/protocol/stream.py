"""DeepSeek SSE response parser, citation formatter, and token estimator."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

type StreamDelta = tuple[Literal["reasoning", "content"], str]

FINISH_REASONS = {
    "FINISHED": "stop",
    "INCOMPLETE": "length",
    "CONTENT_FILTER": "content_filter",
    "CONTEXT_LENGTH_EXCEEDED": "length",
    "TIMEOUT": "stop",
}


@dataclass(slots=True)
class _StreamFragment:
    """Internal representation of one DeepSeek response fragment."""

    id: Any
    type: str
    content: str = ""


class DeepSeekStreamParser:
    """Incremental JSON-patch SSE parser for chat.deepseek.com streams."""

    _THINK_FRAGMENTS = frozenset({"THINK", "THINKING", "REASONING"})
    _HIDDEN_FRAGMENTS = frozenset({"SEARCH"})
    _LEGACY_CITE_RE = re.compile(r"^(\d+)/cite_index$")

    def __init__(self) -> None:
        self.fragments: list[_StreamFragment] = []
        self.status: str | None = None
        self.token_usage: int | None = None
        self.response_message_id: Any = None
        self.model_type: str | None = None
        self.search_results: dict[int, dict[str, Any]] = {}
        self.lines_seen = 0
        self.data_events = 0
        self.last_event = ""
        self.trace_events: list[str] = []
        self.stream_error: tuple[Any, str] | None = None
        self._emitted: dict[Any, int] = {}
        self._path: str | None = None
        self._op: str | None = None
        self._legacy_results: list[Any] = []

    def begin_stream(self) -> None:
        """Reset per-stream sticky operation/path state before reading a stream."""
        self._path = None
        self._op = None
        self.status = None
        self.lines_seen = 0
        self.data_events = 0
        self.last_event = ""
        self.trace_events = []
        self.stream_error = None

    @property
    def terminal(self) -> bool:
        """Return whether the parser has observed a terminal finish status."""
        return self.status in FINISH_REASONS

    def _record_trace(self, text: str) -> None:
        if len(self.trace_events) < 12:
            self.trace_events.append(text[:240])

    def feed(self, line: str) -> list[StreamDelta]:
        """Parse one SSE line and return emitted (kind, text) deltas."""
        line = line.rstrip("\r\n")
        if line:
            self.lines_seen += 1
        if line.startswith("event:"):
            self.last_event = line[:300]
            self._record_trace(line)
            return []
        if not line.startswith("data:"):
            return []
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            return []
        try:
            event = json.loads(payload)
        except ValueError:
            self.last_event = payload[:300]
            self._record_trace(payload)
            return []
        if not isinstance(event, dict):
            return []
        self.data_events += 1
        self.last_event = payload[:300]
        out: list[StreamDelta] = []
        if "v" not in event:
            self._record_trace(payload)
            self._handle_control_event(event)
            return out
        if isinstance(event.get("o"), str):
            self._op = event["o"]
        if isinstance(event.get("p"), str):
            self._path = event["p"]
        for path, op, value in self._expand(self._path, self._op, event.get("v")):
            self._apply(path, op, value, out)
        return out

    def _handle_control_event(self, event: dict[str, Any]) -> None:
        if "response_message_id" in event:
            self.response_message_id = event.get("response_message_id")
            if isinstance(event.get("model_type"), str):
                self.model_type = event["model_type"]
            return
        if event.get("type") == "error":
            code = event.get("finish_reason") or event.get("code") or "stream_error"
            msg = (
                event.get("content")
                or event.get("message")
                or event.get("msg")
                or f"DeepSeek stream error ({code})"
            )
            self.stream_error = (code, str(msg))
            return
        code = event.get("code")
        if code not in (None, 0):
            msg = event.get("msg") or event.get("message") or f"DeepSeek stream error ({code})"
            self.stream_error = (code, str(msg))
            return
        err = event.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("msg") or "DeepSeek stream error"
            self.stream_error = (err.get("code"), str(msg))
        elif isinstance(err, str) and err:
            self.stream_error = (None, err)

    @classmethod
    def _expand(
        cls,
        path: str | None,
        op: str | None,
        value: Any,
    ) -> list[tuple[str | None, str | None, Any]]:
        if op != "BATCH":
            return [(path, op, value)]
        if not isinstance(value, list):
            return []
        flat: list[tuple[str | None, str | None, Any]] = []
        sub_op: str | None = None
        sub_path: str | None = None
        for item in value:
            if not isinstance(item, dict):
                continue
            if isinstance(item.get("o"), str):
                sub_op = item["o"]
            if isinstance(item.get("p"), str):
                sub_path = item["p"]
            for rel, item_op, item_value in cls._expand(sub_path, sub_op, item.get("v")):
                full = f"{path}/{rel}" if path and rel else (path or rel)
                flat.append((full, item_op, item_value))
        return flat

    def _apply(
        self,
        path: str | None,
        op: str | None,
        value: Any,
        out: list[StreamDelta],
    ) -> None:
        if not path:
            if isinstance(value, dict) and isinstance(value.get("response"), dict):
                self._merge_response(value["response"], out)
            elif isinstance(value, str):
                self._legacy_append("content", value, op, out)
            return
        if path == "response":
            if isinstance(value, dict):
                self._merge_response(value, out)
            return
        if not path.startswith("response/"):
            return
        key = path[len("response/") :]
        if key == "fragments":
            self._apply_fragments_root(op, value, out)
            return
        if key.startswith("fragments/"):
            self._apply_fragment_path(key, op, value, out)
            return
        self._apply_response_field(key, op, value, out)

    def _apply_fragments_root(
        self,
        op: str | None,
        value: Any,
        out: list[StreamDelta],
    ) -> None:
        if isinstance(value, list):
            for fragment in value:
                self._add_fragment(fragment, out)
        elif isinstance(value, dict):
            self._add_fragment(value, out)
        elif isinstance(value, str) and self.fragments:
            self._set_content(self.fragments[-1], value, op, out)

    def _apply_fragment_path(
        self,
        key: str,
        op: str | None,
        value: Any,
        out: list[StreamDelta],
    ) -> None:
        parts = key.split("/", 2)
        try:
            index = int(parts[1])
        except ValueError:
            return
        fragment = self._fragment_at(index)
        if fragment is None:
            return
        field = parts[2] if len(parts) > 2 else ""
        if not field:
            if isinstance(value, dict):
                self._add_fragment({**value, "id": fragment.id}, out)
        elif field == "content":
            if isinstance(value, str):
                self._set_content(fragment, value, op, out)
        elif field == "results":
            if isinstance(value, list):
                self._index_results(value)
        elif field == "type" and isinstance(value, str):
            fragment.type = value.upper()

    def _apply_response_field(
        self,
        key: str,
        op: str | None,
        value: Any,
        out: list[StreamDelta],
    ) -> None:
        if key == "status":
            if isinstance(value, str):
                self.status = value
        elif key == "accumulated_token_usage":
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                self.token_usage = int(value)
        elif key == "search_results":
            self._legacy_search_results(op, value)
        elif key in ("content", "thinking_content") and isinstance(value, str):
            kind: Literal["reasoning", "content"] = (
                "reasoning" if key == "thinking_content" else "content"
            )
            self._legacy_append(kind, value, op, out)

    def _merge_response(self, response: dict[str, Any], out: list[StreamDelta]) -> None:
        status = response.get("status")
        if isinstance(status, str) and status != "WIP":
            self.status = status
        usage = response.get("accumulated_token_usage")
        if isinstance(usage, (int, float)) and not isinstance(usage, bool) and usage:
            self.token_usage = int(usage)
        fragments = response.get("fragments")
        if isinstance(fragments, list):
            for fragment in fragments:
                self._add_fragment(fragment, out)
        if isinstance(response.get("search_results"), list):
            self._legacy_search_results("SET", response["search_results"])

    def _fragment_at(self, index: int) -> _StreamFragment | None:
        try:
            return self.fragments[index]
        except IndexError:
            return None

    def _add_fragment(self, raw: Any, out: list[StreamDelta]) -> None:
        if not isinstance(raw, dict):
            return
        fid = raw.get("id")
        fragment = None
        if fid is not None:
            fragment = next((f for f in self.fragments if f.id == fid), None)
        if fragment is None:
            fragment = _StreamFragment(id=fid, type=str(raw.get("type") or "").upper())
            self.fragments.append(fragment)
        elif raw.get("type"):
            fragment.type = str(raw["type"]).upper()
        if isinstance(raw.get("results"), list):
            self._index_results(raw["results"])
        if isinstance(raw.get("content"), str):
            self._set_content(fragment, raw["content"], "SET", out)

    def _set_content(
        self,
        fragment: _StreamFragment,
        text: str,
        op: str | None,
        out: list[StreamDelta],
    ) -> None:
        fragment.content = (fragment.content + text) if op == "APPEND" else text
        ftype = fragment.type
        if ftype in self._HIDDEN_FRAGMENTS or ftype.startswith("TOOL"):
            return
        kind: Literal["reasoning", "content"] = (
            "reasoning" if ftype in self._THINK_FRAGMENTS else "content"
        )
        key = fragment.id if fragment.id is not None else id(fragment)
        content = fragment.content
        done = self._emitted.get(key, 0)
        if len(content) > done:
            out.append((kind, content[done:]))
            self._emitted[key] = len(content)

    def _legacy_append(
        self,
        kind: Literal["reasoning", "content"],
        text: str,
        op: str | None,
        out: list[StreamDelta],
    ) -> None:
        fid = "__legacy_" + kind
        fragment = next((f for f in self.fragments if f.id == fid), None)
        if fragment is None:
            fragment = _StreamFragment(
                id=fid,
                type="THINK" if kind == "reasoning" else "RESPONSE",
            )
            self.fragments.append(fragment)
        self._set_content(fragment, text, "SET" if op == "SET" else "APPEND", out)

    def _index_results(self, results: list[Any]) -> None:
        for result in results:
            if isinstance(result, dict) and isinstance(result.get("cite_index"), int):
                self.search_results[result["cite_index"]] = result

    def _legacy_search_results(self, op: str | None, value: Any) -> None:
        if not isinstance(value, list):
            return
        if op != "BATCH":
            self._legacy_results = list(value)
        else:
            for item in value:
                raw_p = item.get("p") if isinstance(item, dict) else ""
                match = self._LEGACY_CITE_RE.match(str(raw_p))
                if match and int(match.group(1)) < len(self._legacy_results):
                    entry = self._legacy_results[int(match.group(1))]
                    if isinstance(entry, dict):
                        entry["cite_index"] = item.get("v")
        self._index_results(self._legacy_results)


class CitationFormatter:
    """Rewrites inline [citation:N] markers and formats trailing source links."""

    _CITATION_RE = re.compile(r"\[citation:(\d+)\]")
    _CITATION_PARTIAL_RE = re.compile(
        r"\[(?:c(?:i(?:t(?:a(?:t(?:i(?:o(?:n(?::\d*)?)?)?)?)?)?)?)?)?\Z"
    )

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.cited: list[int] = []
        self._pending = ""

    def feed(self, text: str) -> str:
        """Process a streamed text delta while buffering split citation markers."""
        if self.mode == "off":
            return text
        buf = self._pending + text
        match = self._CITATION_PARTIAL_RE.search(buf)
        if match:
            self._pending, buf = buf[match.start() :], buf[: match.start()]
        else:
            self._pending = ""
        return self._convert(buf)

    def flush(self) -> str:
        """Flush any buffered incomplete citation marker at stream end."""
        buf = self._pending
        self._pending = ""
        return buf if self.mode == "off" else self._convert(buf)

    def _convert(self, text: str) -> str:
        def replace(match: re.Match[str]) -> str:
            number = int(match.group(1))
            if number not in self.cited:
                self.cited.append(number)
            return "" if self.mode == "strip" else f"[{number}]"

        return self._CITATION_RE.sub(replace, text)

    def references(self, results: dict[int, dict[str, Any]]) -> str:
        """Build the trailing markdown Sources list for cited search results."""
        if self.mode != "number" or not self.cited:
            return ""
        lines: list[str] = []
        for number in sorted(self.cited):
            result = results.get(number)
            if result is None:
                continue
            url = str(result.get("url") or "").strip()
            if not url:
                continue
            title = str(result.get("title") or result.get("site_name") or url)
            title = " ".join(title.replace("[", "(").replace("]", ")").split())
            if any(ch in url for ch in " ()<>"):
                url = "<" + url.replace(" ", "%20").replace("<", "%3C").replace(">", "%3E") + ">"
            lines.append(f"- [{number}] [{title}]({url})")
        return "\n\nSources:\n" + "\n".join(lines) if lines else ""


class TokenEstimator:
    """Approximate token counter for completion and prompt text."""

    @staticmethod
    def estimate(text: str) -> int:
        """Estimate token count distinguishing CJK characters from ASCII/Latin text."""
        if not text:
            return 0
        wide = sum(
            1
            for ch in text
            if "\u2e80" <= ch <= "\u9fff"
            or "\uac00" <= ch <= "\ud7af"
            or "\uf900" <= ch <= "\ufaff"
        )
        return wide + (len(text) - wide + 3) // 4


estimate_tokens = TokenEstimator.estimate
