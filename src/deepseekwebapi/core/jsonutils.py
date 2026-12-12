"""JavaScript-compatible JSON and string codec."""

from __future__ import annotations

import json
import math
from typing import Any


class JsCodec:
    """JavaScript-compatible string trimming, serialization, and strict JSON parsing."""

    WHITESPACE = (
        "\t\n\v\f\r \u00a0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006"
        "\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000\ufeff"
    )

    @classmethod
    def trim(cls, value: str) -> str:
        """Trim whitespace using JavaScript String.prototype.trim semantics."""
        return value.strip(cls.WHITESPACE)

    @staticmethod
    def stringify(value: object) -> str:
        """Serialize a value like JavaScript JSON.stringify."""
        return json.dumps(value, separators=(",", ":"), ensure_ascii=False)

    @staticmethod
    def _reject_constant(token: str) -> Any:
        raise ValueError(f"invalid JSON constant {token}")

    @classmethod
    def parse_strict(cls, raw: str) -> Any:
        """Parse JSON strictly, rejecting NaN and Infinity."""
        return json.loads(raw, parse_constant=cls._reject_constant)

    @classmethod
    def parse_or_none(cls, raw: str) -> Any:
        """Parse JSON strictly, returning None on invalid input."""
        try:
            return cls.parse_strict(raw)
        except ValueError, RecursionError:
            return None

    @staticmethod
    def is_truthy(value: object) -> bool:
        """Evaluate truthiness following JavaScript semantics."""
        if value is None or value is False or value == "":
            return False
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value != 0 and not math.isnan(value)
        return True

    @staticmethod
    def to_string(value: object) -> str:
        """Convert JSON-like values to strings matching JavaScript String(value)."""
        if isinstance(value, str):
            return value
        if isinstance(value, bool):
            return "true" if value else "false"
        if value is None:
            return "null"
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value)


JS_WHITESPACE = JsCodec.WHITESPACE
js_trim = JsCodec.trim
js_stringify = JsCodec.stringify
json_strict = JsCodec.parse_strict
json_or_none = JsCodec.parse_or_none
js_truthy = JsCodec.is_truthy
js_string = JsCodec.to_string
