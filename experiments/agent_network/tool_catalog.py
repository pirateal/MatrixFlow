"""Canonical model-visible tool catalogue for the first worker milestone."""
from __future__ import annotations

from tool_calls import ToolRegistry

OPENAI_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "system.inspect",
            "description": "Read basic CPU and runtime metadata from this worker. No commands or files are accessed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "scope": {
                        "type": "string",
                        "enum": ["cpu", "runtime"],
                        "description": "cpu returns CPU/platform basics; runtime also returns Python runtime metadata.",
                    }
                },
                "required": ["scope"],
                "additionalProperties": False,
            },
        },
    }
]

TOOL_REGISTRY = ToolRegistry({
    "system.inspect": {
        "required": ["scope"],
        "properties": {"scope": {"type": "string"}},
        "additionalProperties": False,
    }
})
