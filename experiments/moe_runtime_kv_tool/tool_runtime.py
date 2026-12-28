"""Allowlisted tool-call protocol for a model inference controller.

The model emits structured requests; this layer validates and dispatches only
registered tools. It never evaluates model-provided code or shell commands.
"""
from __future__ import annotations
from dataclasses import dataclass
import json
import math
import re
from typing import Any, Callable


class ToolCallError(ValueError):
    pass


@dataclass(frozen=True)
class ToolSpec:
    name: str
    required: dict[str, type]
    handler: Callable[[dict[str, Any]], Any]
    description: str = ""


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        if not spec.name or spec.name in self._tools:
            raise ValueError(f"invalid or duplicate tool: {spec.name!r}")
        self._tools[spec.name] = spec

    def execute(self, call: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(call, dict):
            raise ToolCallError("tool call must be an object")
        name, call_id, arguments = call.get("name"), call.get("id"), call.get("arguments")
        if not isinstance(name, str) or not isinstance(call_id, str) or not call_id:
            raise ToolCallError("tool call requires string id and name")
        if name not in self._tools:
            raise ToolCallError(f"tool is not allowlisted: {name}")
        if not isinstance(arguments, dict):
            raise ToolCallError("tool arguments must be an object")
        spec = self._tools[name]
        missing = set(spec.required) - set(arguments)
        extra = set(arguments) - set(spec.required)
        if missing or extra:
            raise ToolCallError(f"argument mismatch; missing={sorted(missing)}, extra={sorted(extra)}")
        for key, expected in spec.required.items():
            value = arguments[key]
            if expected is int and isinstance(value, bool):
                raise ToolCallError(f"argument {key} must be int")
            if not isinstance(value, expected):
                raise ToolCallError(f"argument {key} has invalid type")
        result = spec.handler(arguments)
        return {"type": "tool_result", "id": call_id, "name": name, "result": result}


def build_demo_registry() -> ToolRegistry:
    registry = ToolRegistry()

    def calculator(args: dict[str, Any]) -> dict[str, float]:
        a, b, op = float(args["a"]), float(args["b"]), args["op"]
        if not math.isfinite(a) or not math.isfinite(b):
            raise ToolCallError("calculator inputs must be finite")
        if op == "add":
            result = a + b
        elif op == "subtract":
            result = a - b
        elif op == "multiply":
            result = a * b
        elif op == "divide":
            if b == 0:
                raise ToolCallError("division by zero")
            result = a / b
        else:
            raise ToolCallError(f"unsupported calculator operation: {op}")
        return {"value": result}

    registry.register(ToolSpec(
        name="calculator",
        required={"a": (int, float), "b": (int, float), "op": str},
        handler=calculator,
        description="Perform one bounded arithmetic operation.",
    ))
    return registry


def parse_model_event(text: str) -> dict[str, Any]:
    try:
        event = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ToolCallError("model event is not valid JSON") from exc
    if not isinstance(event, dict) or event.get("type") not in ("tool_call", "final"):
        raise ToolCallError("model event type must be tool_call or final")
    if event["type"] == "tool_call":
        for field in ("id", "name", "arguments"):
            if field not in event:
                raise ToolCallError(f"tool_call missing {field}")
    return event


class ToolCallController:
    """Control-state model: generate -> tool wait -> resume -> final."""

    def __init__(self, registry: ToolRegistry, max_tool_calls: int = 4):
        if max_tool_calls < 0:
            raise ValueError("max_tool_calls cannot be negative")
        self.registry = registry
        self.max_tool_calls = max_tool_calls

    def run_turn(self, model_step: Callable[[list[dict[str, Any]]], str],
                 messages: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        history = list(messages or [])
        calls = 0
        while True:
            event = parse_model_event(model_step(history))
            if event["type"] == "final":
                return {"status": "complete", "text": str(event.get("text", "")),
                        "tool_calls": calls, "messages": history}
            if calls >= self.max_tool_calls:
                raise ToolCallError("tool-call limit exceeded")
            result = self.registry.execute(event)
            history.append({"role": "assistant", "tool_call": event})
            history.append({"role": "tool", "content": result})
            calls += 1


_QWEN3_TOOL_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def parse_qwen3_tool_calls(text: str, first_call_index: int = 0) -> tuple[list[dict[str, Any]], str]:
    """Parse Qwen3/Hermes-style <tool_call>{JSON}</tool_call> blocks.

    Qwen3 raw generations may contain multiple tool calls and additional
    reasoning/content. The model's arguments field must decode to an object.
    """
    matches = list(_QWEN3_TOOL_BLOCK.finditer(text))
    if not matches:
        return [], text.strip()
    calls = []
    for offset, match in enumerate(matches):
        try:
            payload = json.loads(match.group(1))
        except json.JSONDecodeError as exc:
            raise ToolCallError("Qwen3 tool_call block contains invalid JSON") from exc
        if not isinstance(payload, dict):
            raise ToolCallError("Qwen3 tool_call payload must be an object")
        name = payload.get("name")
        arguments = payload.get("arguments")
        if not isinstance(name, str) or not isinstance(arguments, dict):
            raise ToolCallError("Qwen3 tool_call requires name and object arguments")
        calls.append({
            "id": str(payload.get("id") or f"qwen3-call-{first_call_index + offset + 1}"),
            "name": name,
            "arguments": arguments,
        })
    residual = _QWEN3_TOOL_BLOCK.sub("", text).strip()
    return calls, residual


class Qwen3ToolCallController:
    """Qwen3-specific multi-tool controller with special user tool responses."""

    def __init__(self, registry: ToolRegistry, max_tool_calls: int = 8):
        if max_tool_calls < 0:
            raise ValueError("max_tool_calls cannot be negative")
        self.registry = registry
        self.max_tool_calls = max_tool_calls

    def run_turn(self, model_step: Callable[[list[dict[str, Any]]], str],
                 messages: list[dict[str, Any]] | None = None) -> dict[str, Any]:
        history = list(messages or [])
        calls_executed = 0
        while True:
            generated = model_step(history)
            calls, residual = parse_qwen3_tool_calls(generated, calls_executed)
            if not calls:
                return {
                    "status": "complete",
                    "text": residual,
                    "tool_calls": calls_executed,
                    "messages": history,
                }
            if calls_executed + len(calls) > self.max_tool_calls:
                raise ToolCallError("Qwen3 tool-call limit exceeded")
            history.append({
                "role": "assistant",
                "content": residual,
                "tool_calls": calls,
            })
            responses = []
            for call in calls:
                result = self.registry.execute(call)
                responses.append(
                    "<tool_response>" +
                    json.dumps({"name": call["name"], "result": result["result"]},
                               sort_keys=True) +
                    "</tool_response>"
                )
            # Qwen3's documented template supplies tool results as a user message.
            history.append({"role": "user", "content": "\n".join(responses)})
            calls_executed += len(calls)
