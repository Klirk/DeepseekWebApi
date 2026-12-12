"""Prompt building, streaming, and tool-call parsing."""

from __future__ import annotations

from .prompt import (
    ModelOptionsResolver,
    PromptBuilder,
    build_tool_conversation_prompt,
    messages_to_prompt,
    resolve_model_options,
    serialize_deepseek_tool_prompt,
)
from .stream import CitationFormatter, DeepSeekStreamParser, TokenEstimator, estimate_tokens

__all__ = [
    "CitationFormatter",
    "DeepSeekStreamParser",
    "ModelOptionsResolver",
    "PromptBuilder",
    "TokenEstimator",
    "build_tool_conversation_prompt",
    "estimate_tokens",
    "messages_to_prompt",
    "resolve_model_options",
    "serialize_deepseek_tool_prompt",
]
