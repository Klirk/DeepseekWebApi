"""Tool definitions and fuzzy name matching for a request."""

from __future__ import annotations

import re
import secrets
import string
from typing import Any

from ...core.jsonutils import JsCodec


class ToolNameMatcher:
    """Normalizes and fuzzy-matches emitted tool names against requested tool schemas."""

    _NON_ALNUM_RE = re.compile(r"[^a-z0-9]")

    @classmethod
    def normalize(cls, name: str) -> str:
        """Lowercase and strip non-alphanumeric characters from a tool name."""
        return cls._NON_ALNUM_RE.sub("", name.lower())

    @staticmethod
    def levenshtein(a: str, b: str) -> int:
        """Compute Levenshtein edit distance between two strings."""
        if a == b:
            return 0
        if not a:
            return len(b)
        if not b:
            return len(a)
        previous = list(range(len(b) + 1))
        for i in range(1, len(a) + 1):
            current = [i] + [0] * len(b)
            for j in range(1, len(b) + 1):
                cost = 0 if a[i - 1] == b[j - 1] else 1
                current[j] = min(current[j - 1] + 1, previous[j] + 1, previous[j - 1] + cost)
            previous = current
        return previous[len(b)]

    @classmethod
    def score(cls, emitted: str, original: str, normalized_requested: str) -> float:
        """Score similarity between an emitted tool name and a requested definition."""
        if emitted == original:
            return 1.0
        normalized = cls.normalize(emitted)
        if not normalized or not normalized_requested:
            return 0.0
        if normalized == normalized_requested:
            return 0.98
        shorter = min(len(normalized), len(normalized_requested))
        longer = max(len(normalized), len(normalized_requested))
        if shorter >= 4 and (
            normalized in normalized_requested or normalized_requested in normalized
        ):
            return 0.86 - (longer - shorter) / max(longer, 1) / 4
        similarity = 1 - cls.levenshtein(normalized, normalized_requested) / max(longer, 1)
        return similarity if similarity >= 0.72 else 0.0

    @classmethod
    def resolve(cls, emitted: str, requested: list[tuple[str, str]]) -> str | None:
        """Map an emitted name onto a requested tool via exact, normalized, or fuzzy match."""
        if not requested:
            return emitted
        best_name: str | None = None
        best_score: float | None = None
        second = 0.0
        for original, normalized in requested:
            score = cls.score(emitted, original, normalized)
            if best_score is None or score > best_score:
                second = best_score if best_score is not None else 0.0
                best_name = original
                best_score = score
            elif score > second:
                second = score
        if best_score is None or best_score < 0.72:
            return None
        if best_score < 0.98 and best_score - second < 0.08:
            return None
        return best_name


class ToolContext:
    """Requested tool schemas, normalized name index, and per-request nonce binding."""

    def __init__(self, tools: Any, nonce: str | None = None) -> None:
        self.tools: list[Any] = tools if isinstance(tools, list) else []
        self.nonce = (nonce or self.new_nonce()) if self.tools else ""
        self.requested = self.requested_tool_names(self.tools)

    @staticmethod
    def new_nonce() -> str:
        """Generate an alphanumeric nonce starting with a letter."""
        return secrets.choice(string.ascii_lowercase) + "".join(
            secrets.choice(string.ascii_lowercase + string.digits) for _ in range(7)
        )

    @staticmethod
    def requested_tool_names(tools: object) -> list[tuple[str, str]]:
        """Extract unique (original_name, normalized_name) pairs from tool schemas."""
        if not isinstance(tools, list):
            return []
        names: list[tuple[str, str]] = []
        seen: set[str] = set()
        for tool in tools:
            fn = tool.get("function") if isinstance(tool, dict) else None
            name = (
                JsCodec.trim(fn["name"])
                if isinstance(fn, dict) and isinstance(fn.get("name"), str)
                else ""
            )
            if not name or name in seen:
                continue
            seen.add(name)
            names.append((name, ToolNameMatcher.normalize(name)))
        return names

    @staticmethod
    def find_tool_definition(tools: object, name: str) -> dict[str, Any] | None:
        """Return the tool definition dict matching function.name, or None."""
        if not isinstance(tools, list):
            return None
        for tool in tools:
            if (
                isinstance(tool, dict)
                and isinstance(tool.get("function"), dict)
                and tool["function"].get("name") == name
            ):
                return tool
        return None


new_tool_nonce = ToolContext.new_nonce
get_requested_tool_names = ToolContext.requested_tool_names
resolve_requested_tool_name = ToolNameMatcher.resolve
