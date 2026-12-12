"""Tool calling support via prompt serialization and response markup parsing."""

from __future__ import annotations

from .context import (
    ToolContext,
    ToolNameMatcher,
    get_requested_tool_names,
    new_tool_nonce,
    resolve_requested_tool_name,
)
from .jsonish import LooseJsonParser, parse_loose_json_object, to_arguments_string
from .parse import (
    DeepSeekToolCallParser,
    finalize_bound_calls,
    finalize_parsed_tool_calls,
    has_malformed_deepseek_tool_intent,
    has_malformed_deepseek_tool_markup,
    parse_deepseek_tool_calls,
    parse_tool_calls_from_text,
)
from .schema import JsonSchemaValidator, json_schema_valid, validate_tool_arguments

__all__ = [
    "DeepSeekToolCallParser",
    "JsonSchemaValidator",
    "LooseJsonParser",
    "ToolContext",
    "ToolNameMatcher",
    "finalize_bound_calls",
    "finalize_parsed_tool_calls",
    "get_requested_tool_names",
    "has_malformed_deepseek_tool_intent",
    "has_malformed_deepseek_tool_markup",
    "json_schema_valid",
    "new_tool_nonce",
    "parse_deepseek_tool_calls",
    "parse_loose_json_object",
    "parse_tool_calls_from_text",
    "resolve_requested_tool_name",
    "to_arguments_string",
    "validate_tool_arguments",
]
