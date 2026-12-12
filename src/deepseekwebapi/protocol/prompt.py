"""Request-to-prompt serialization and model option resolution."""

from __future__ import annotations

import re
from typing import Any, ClassVar

from ..core.constants import DEFAULT_AUTO_HISTORY_WINDOW
from ..core.jsonutils import JsCodec


class PromptBuilder:
    """Converts OpenAI chat messages and tool definitions into DeepSeek prompts."""

    _MARKDOWN_IMAGE_RE = re.compile(r"!\[.*?\]\(.*?\)")
    _LABELS: ClassVar[dict[str, str]] = {
        "assistant": "Assistant: ",
        "tool": "Tool result ",
        "user": "User: ",
    }

    @staticmethod
    def message_text(content: object, keep_falsy: bool = False) -> str:
        """Extract text parts from a string or structured content array."""
        if isinstance(content, list):
            return "\n".join(
                JsCodec.to_string(item.get("text")) if item.get("text") is not None else ""
                for item in content
                if isinstance(item, dict) and item.get("type") in ("text", "input_text")
            )
        if content is None or (not keep_falsy and not JsCodec.is_truthy(content)):
            return ""
        return JsCodec.to_string(content)

    @classmethod
    def messages_to_prompt(cls, messages: list[dict[str, Any]], history_window: int = 0) -> str:
        """Flatten chat messages into a single prompt string for DeepSeek web."""
        if not messages:
            return ""
        system_parts: list[str] = []
        conversation: list[tuple[str, str]] = []
        call_names: dict[str, str] = {}
        last_user = ""
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            text = JsCodec.trim(cls.message_text(message.get("content")))
            if role in ("system", "developer"):
                if text:
                    system_parts.append(text)
            elif role in ("user", "assistant"):
                if text:
                    conversation.append((role, text))
                if role == "user":
                    last_user = text
                calls = message.get("tool_calls")
                for call in calls if isinstance(calls, list) else []:
                    fn = call.get("function") if isinstance(call, dict) else None
                    if isinstance(fn, dict) and call.get("id") and isinstance(fn.get("name"), str):
                        call_names[call["id"]] = fn["name"]
            elif role == "tool" and text:
                name = (
                    call_names.get(message.get("tool_call_id") or "")
                    or message.get("name")
                    or "tool"
                )
                conversation.append(("tool", f"({name}) {text}"))

        parts: list[str] = []
        if system_parts:
            parts.append("\n\n".join(system_parts))
        window = (
            history_window
            if history_window > 0
            else (DEFAULT_AUTO_HISTORY_WINDOW if len(conversation) > 1 else 0)
        )
        if window > 0 and len(conversation) > 1:
            parts.append(
                "\n\n".join(cls._LABELS[role] + text for role, text in conversation[-window:])
            )
        elif last_user:
            parts.append(last_user)
        return cls._MARKDOWN_IMAGE_RE.sub("", "\n\n".join(parts))

    @classmethod
    def build_tool_conversation_prompt(
        cls,
        messages: list[dict[str, Any]],
        tool_system_prompt: str,
    ) -> str:
        """Replay a full tool-calling trajectory including earlier tool calls and results."""
        system_parts = [tool_system_prompt] if tool_system_prompt else []
        lines: list[str] = []
        call_names: dict[str, str] = {}
        saw_tool_activity = False
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            if role in ("system", "developer"):
                text = JsCodec.trim(cls.message_text(message.get("content"), keep_falsy=True))
                if text:
                    system_parts.append(text)
            elif role == "user":
                text = JsCodec.trim(cls.message_text(message.get("content"), keep_falsy=True))
                if text:
                    lines.append(f"User: {text}")
            elif role == "assistant":
                text = JsCodec.trim(cls.message_text(message.get("content"), keep_falsy=True))
                raw_calls = message.get("tool_calls")
                calls: list[Any] = raw_calls if isinstance(raw_calls, list) else []
                parts = [text] if text else []
                for call in calls:
                    fn = call.get("function") if isinstance(call, dict) else None
                    name = (
                        fn.get("name")
                        if isinstance(fn, dict) and isinstance(fn.get("name"), str)
                        else ""
                    )
                    raw_args = fn.get("arguments") if isinstance(fn, dict) else None
                    if isinstance(raw_args, str) and raw_args:
                        args = raw_args
                    else:
                        args = JsCodec.stringify(raw_args if raw_args is not None else {})
                    if isinstance(call, dict) and call.get("id"):
                        call_names[call["id"]] = name
                    parts.append(
                        f'<tool>{{"name": {JsCodec.stringify(name)}, "arguments": {args}}}</tool>'
                    )
                    saw_tool_activity = True
                if parts:
                    lines.append("Assistant: " + "\n".join(parts))
            elif role == "tool":
                text = JsCodec.trim(cls.message_text(message.get("content"), keep_falsy=True))
                name = (
                    call_names.get(message.get("tool_call_id") or "")
                    or message.get("name")
                    or "tool"
                )
                lines.append(f"Tool result ({name}): {text or '(no output)'}")
                saw_tool_activity = True

        parts = []
        if system_parts:
            parts.append("\n\n".join(system_parts))
        if lines:
            parts.append("\n\n".join(lines))
        if saw_tool_activity:
            parts.append(
                "Continue the task using the tool results above. Do NOT repeat tool calls that "
                "already succeeded; perform the next step or give the final answer."
            )
        return cls._MARKDOWN_IMAGE_RE.sub("", "\n\n".join(parts))

    @staticmethod
    def serialize_tool_prompt(tools: object, nonce: str) -> str:
        """Render OpenAI tool schemas into a nonce-bound DeepSeek prompt contract."""
        if not isinstance(tools, list) or not tools or not nonce:
            return ""
        lines: list[str] = []
        for tool in tools:
            fn = tool.get("function") if isinstance(tool, dict) else None
            if not isinstance(fn, dict) or not fn.get("name"):
                continue
            raw_desc = fn.get("description")
            desc = raw_desc if isinstance(raw_desc, str) and raw_desc else ""
            try:
                schema = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else None
                if schema is not None:
                    raw_props = schema.get("properties")
                    properties = raw_props if isinstance(raw_props, dict) else {}
                    raw_req = schema.get("required")
                    required = (
                        [r for r in raw_req if isinstance(r, str)]
                        if isinstance(raw_req, list)
                        else []
                    )
                    bound = dict(schema)
                    bound["properties"] = {
                        **properties,
                        "_nonce": {"type": "string", "const": nonce},
                    }
                    bound["required"] = list(dict.fromkeys([*required, "_nonce"]))
                else:
                    bound = fn.get("parameters")
                params = JsCodec.stringify(bound) if JsCodec.is_truthy(bound) else ""
            except TypeError, ValueError:
                params = ""
            desc_part = f": {desc}" if desc else ""
            params_part = f"\n  parameters: {params}" if params else ""
            lines.append(f"- {fn['name']}{desc_part}{params_part}")
        if not lines:
            return ""
        dsml_tag = "\uff5c\uff5cDSML\uff5c\uff5c"
        return "\n".join(
            [
                "You can call tools. To call a tool, output ONLY this exact block "
                "(no markdown fence):",
                f'<tool>{{"name": "<tool_name>", "arguments": {{ ... }}, "_nonce": "{nonce}"}}'
                "</tool>",
                "Rules:",
                "- Use exactly <tool>...</tool>. Do NOT use <tool:name>, <tool_call>, <name>, "
                f"<parameter>, id=/name= attributes, <{dsml_tag}> markers, or code fences.",
                f'- Include the secret binding "_nonce": "{nonce}" exactly as shown.',
                '- "name" must be one of the tools below; "arguments" must be a JSON object.',
                "- When a tool is needed, emit the <tool> block instead of only describing "
                "the plan.",
                "- Emit one <tool> block per call; you may put several blocks back to back.",
                "- If your runtime forces DSML instead, every DSML invoke MUST include this "
                "exact binding:",
                f'<{dsml_tag} parameter name="_nonce" string="true">{nonce}</{dsml_tag} parameter>',
                "  A DSML invoke without that binding is invalid and will be rejected.",
                "- If no tool is needed, just answer normally without any <tool> block.",
                "",
                "Available tools:",
                *lines,
            ]
        )


class ModelOptionsResolver:
    """Resolves upstream DeepSeek flags from model names and request parameters."""

    @staticmethod
    def resolve(model: str, body: dict[str, Any]) -> tuple[str, bool, bool]:
        """Return (model_type, thinking_enabled, search_enabled)."""
        name = (model or "").lower()
        model_type = "expert" if "pro" in name or "expert" in name else "default"
        thinking_flag = body.get("thinking")
        effort = body.get("reasoning_effort")
        thinking = (
            any(key in name for key in ("r1", "think", "reason"))
            or body.get("thinking_enabled") is True
            or thinking_flag is True
            or (isinstance(thinking_flag, dict) and thinking_flag.get("type") == "enabled")
            or (JsCodec.is_truthy(effort) and str(effort).lower() != "none")
        )
        search = (
            "search" in name
            or body.get("search_enabled") is True
            or body.get("search") is True
            or body.get("web_search") is True
            or isinstance(body.get("web_search_options"), dict)
        )
        return model_type, bool(thinking), bool(search)


message_text = PromptBuilder.message_text
messages_to_prompt = PromptBuilder.messages_to_prompt
build_tool_conversation_prompt = PromptBuilder.build_tool_conversation_prompt
serialize_deepseek_tool_prompt = PromptBuilder.serialize_tool_prompt
resolve_model_options = ModelOptionsResolver.resolve
