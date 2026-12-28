"""Strict parser for OpenAI-compatible model tool-call responses.

Parsed calls are proposals only. The caller must authorize each call through
MatrixFlow policy before dispatching it to an executor.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, Mapping

MAX_TOOL_ARGUMENT_BYTES = 16 * 1024
_NAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_.-]{0,63}$")


class ToolCallError(ValueError):
    """Raised for malformed, unknown, or invalid model tool calls."""


@dataclass(frozen=True)
class ToolCall:
    call_id: str
    name: str
    arguments: Dict[str, Any]


class ToolRegistry:
    """Allowlist of tool names and minimal JSON-schema-like argument checks."""

    def __init__(self, schemas: Mapping[str, Mapping[str, Any]]):
        self.schemas = dict(schemas)
        for name, schema in self.schemas.items():
            if not _NAME_RE.fullmatch(name) or not isinstance(schema, Mapping):
                raise ValueError("invalid tool registry entry")

    def validate(self, name: str, arguments: Dict[str, Any]) -> None:
        if name not in self.schemas:
            raise ToolCallError("tool is not registered")
        schema = self.schemas[name]
        required = schema.get("required", [])
        properties = schema.get("properties", {})
        if not isinstance(required, list) or not isinstance(properties, Mapping):
            raise ValueError("invalid local tool schema")
        missing = [key for key in required if key not in arguments]
        if missing:
            raise ToolCallError("missing required arguments: " + ", ".join(missing))
        if schema.get("additionalProperties", False) is False:
            unknown = set(arguments) - set(properties)
            if unknown:
                raise ToolCallError("unknown arguments: " + ", ".join(sorted(unknown)))
        for key, value in arguments.items():
            prop = properties.get(key, {})
            expected = prop.get("type") if isinstance(prop, Mapping) else None
            if expected == "string" and not isinstance(value, str):
                raise ToolCallError("%s must be a string" % key)
            if expected == "integer" and (isinstance(value, bool) or not isinstance(value, int)):
                raise ToolCallError("%s must be an integer" % key)
            if expected == "boolean" and not isinstance(value, bool):
                raise ToolCallError("%s must be a boolean" % key)
            if expected == "object" and not isinstance(value, dict):
                raise ToolCallError("%s must be an object" % key)


def parse_openai_tool_calls(response: Mapping[str, Any], registry: ToolRegistry) -> list[ToolCall]:
    """Extract and validate tool calls from a chat-completions response."""
    try:
        choices = response["choices"]
        message = choices[0]["message"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ToolCallError("response has no first choice message") from exc
    raw_calls = message.get("tool_calls", [])
    if not isinstance(raw_calls, list):
        raise ToolCallError("tool_calls must be a list")
    parsed, seen_ids = [], set()
    for raw in raw_calls:
        try:
            call_id = raw["id"]
            function = raw["function"]
            name = function["name"]
            raw_arguments = function["arguments"]
        except (KeyError, TypeError) as exc:
            raise ToolCallError("malformed tool call") from exc
        if not isinstance(call_id, str) or not call_id or len(call_id) > 128:
            raise ToolCallError("invalid tool call id")
        if call_id in seen_ids:
            raise ToolCallError("duplicate tool call id")
        seen_ids.add(call_id)
        if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
            raise ToolCallError("invalid tool name")
        if not isinstance(raw_arguments, str):
            raise ToolCallError("tool arguments must be a JSON string")
        if len(raw_arguments.encode("utf-8")) > MAX_TOOL_ARGUMENT_BYTES:
            raise ToolCallError("tool arguments exceed size limit")
        try:
            arguments = json.loads(raw_arguments)
        except json.JSONDecodeError as exc:
            raise ToolCallError("tool arguments are not valid JSON") from exc
        if not isinstance(arguments, dict):
            raise ToolCallError("tool arguments must decode to an object")
        registry.validate(name, arguments)
        parsed.append(ToolCall(call_id, name, arguments))
    return parsed
