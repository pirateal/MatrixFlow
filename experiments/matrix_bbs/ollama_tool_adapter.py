"""Strict parser for Ollama/LFM2 tool-call representations.

Never evaluate model-generated Python. The LFM2 parser accepts only simple
function calls with literal keyword arguments, then validates function names
and argument keys against a local allowlist.
"""
from __future__ import annotations

import ast
import json
import re
from typing import Any

REQUIRED_KEYS = {
    "calculator": {"a", "b"},
    "bbs_post_message": {"body"},
    "bbs_read_messages": set(),
}
OPTIONAL_KEYS = {
    "calculator": set(),
    "bbs_post_message": {"parent_id"},
    "bbs_read_messages": set(),
}
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
GRANITE_TOOL_BLOCK = re.compile(r"<tool_call>\\s*(.*?)\\s*</tool_call>", re.DOTALL)
LFM2_BLOCK = re.compile(
    r"<\\|tool_call_start\\|>\\s*(.*?)\\s*<\\|tool_call_end\\|>",
    re.DOTALL,
)


def _normalise(name: Any, arguments: Any, allowed: set[str]) -> dict[str, Any]:
    if not isinstance(name, str) or name not in REQUIRED_KEYS or name not in allowed:
        raise ValueError("TOOL_NOT_ALLOWLISTED")
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, dict):
        raise ValueError("TOOL_ARGUMENTS_MUST_BE_OBJECT")
    keys = set(arguments)
    if not REQUIRED_KEYS[name].issubset(keys) or not keys.issubset(
        REQUIRED_KEYS[name] | OPTIONAL_KEYS[name]
    ):
        raise ValueError("TOOL_ARGUMENT_KEYS_INVALID")
    return {"name": name, "arguments": arguments}


def _parse_pythonic(block: str, allowed: set[str]) -> list[dict[str, Any]]:
    """Parse LFM2's [tool_name(key=literal)] format with AST, never eval."""
    try:
        node = ast.parse(block.strip(), mode="eval").body
    except SyntaxError as exc:
        raise ValueError("LFM2_CALL_SYNTAX_INVALID") from exc
    if not isinstance(node, (ast.List, ast.Tuple)):
        raise ValueError("LFM2_CALLS_MUST_BE_LIST")
    calls: list[dict[str, Any]] = []
    for item in node.elts:
        if not isinstance(item, ast.Call) or not isinstance(item.func, ast.Name):
            raise ValueError("LFM2_CALL_MUST_BE_SIMPLE_FUNCTION")
        if item.args or any(keyword.arg is None for keyword in item.keywords):
            raise ValueError("LFM2_CALL_REQUIRES_NAMED_LITERAL_ARGUMENTS")
        arguments: dict[str, Any] = {}
        for keyword in item.keywords:
            if keyword.arg in arguments:
                raise ValueError("DUPLICATE_TOOL_ARGUMENT")
            try:
                arguments[keyword.arg] = ast.literal_eval(keyword.value)
            except (ValueError, TypeError, SyntaxError) as exc:
                raise ValueError("TOOL_ARGUMENT_MUST_BE_LITERAL") from exc
        calls.append(_normalise(item.func.id, arguments, allowed))
    return calls


def extract_tool_calls(message: dict[str, Any],
                       allowed: set[str] | None = None) -> list[dict[str, Any]]:
    """Return validated {name, arguments} records or an empty list.

    Supports native Ollama message.tool_calls, LFM2's special-token Pythonic
    format, and LFM2's JSON function-call format. Unnamed JSON arguments are
    inferred only when exactly one exposed tool schema matches.
    """
    allowed = set(REQUIRED_KEYS) if allowed is None else set(allowed)

    native = message.get("tool_calls") or []
    if native:
        calls = []
        for call in native:
            fn = call.get("function") or {}
            calls.append(_normalise(fn.get("name"), fn.get("arguments", {}), allowed))
        return calls

    content = message.get("content")
    if not isinstance(content, str):
        return []
    content = THINK_BLOCK.sub("", content).strip()

    # Use literal token boundaries rather than regex escaping for these
    # special markers. This keeps the parser independent of regex metacharacters.
    blocks: list[str] = []
    start_token = "<|tool_call_start|>"
    end_token = "<|tool_call_end|>"
    cursor = 0
    while True:
        start = content.find(start_token, cursor)
        if start < 0:
            break
        end = content.find(end_token, start + len(start_token))
        if end < 0:
            raise ValueError("LFM2_TOOL_CALL_END_MISSING")
        blocks.append(content[start + len(start_token):end].strip())
        cursor = end + len(end_token)
    if blocks:
        calls: list[dict[str, Any]] = []
        for block in blocks:
            calls.extend(_parse_pythonic(block, allowed))
        return calls

    # Granite 4's Ollama template wraps JSON function-call objects in
    # <tool_call>...</tool_call>. Parse only the enclosed JSON object.
    granite_blocks = GRANITE_TOOL_BLOCK.findall(content)
    if granite_blocks:
        calls: list[dict[str, Any]] = []
        for block in granite_blocks:
            try:
                payload = json.loads(block)
            except json.JSONDecodeError as exc:
                raise ValueError("GRANITE_TOOL_CALL_JSON_INVALID") from exc
            if not isinstance(payload, dict) or "name" not in payload:
                raise ValueError("GRANITE_TOOL_CALL_OBJECT_INVALID")
            args = payload.get("arguments", payload.get("parameters", {}))
            calls.append(_normalise(payload["name"], args, allowed))
        return calls

    try:
        payload = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        return []

    if isinstance(payload, dict) and "name" in payload:
        args = payload.get("parameters", payload.get("arguments", {}))
        return [_normalise(payload["name"], args, allowed)]

    if isinstance(payload, dict) and isinstance(payload.get("tool_calls"), list):
        calls = []
        for call in payload["tool_calls"]:
            fn = call.get("function") if isinstance(call, dict) else None
            if not isinstance(fn, dict):
                raise ValueError("JSON_TOOL_CALL_INVALID")
            calls.append(_normalise(fn.get("name"), fn.get("arguments", {}), allowed))
        return calls

    if isinstance(payload, dict):
        keys = set(payload)
        matches = [
            name for name in allowed
            if REQUIRED_KEYS[name].issubset(keys)
            and keys.issubset(REQUIRED_KEYS[name] | OPTIONAL_KEYS[name])
        ]
        if len(matches) == 1:
            return [_normalise(matches[0], payload, allowed)]
        if len(allowed) == 1 or len(matches) > 1:
            raise ValueError("JSON_TOOL_NAME_REQUIRED_OR_AMBIGUOUS")
    return []
