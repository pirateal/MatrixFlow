"""Strict parser for Ollama/LFM2 tool-call representations.

Never evaluate model-generated Python. The LFM2 parser accepts only a list of
plain function calls with literal keyword arguments, then validates tool names
and argument keys against the local allowlist.
"""
from __future__ import annotations

import ast
import json
import re
from typing import Any

REQUIRED_KEYS = {
    "calculator": {"a", "b"},
    "bbs_post_message": {"body"},
    "bbs_reply_to_parent": {"body"},
    "bbs_read_messages": set(),
    "task_claim": set(),
    "task_execute": set(),
    "task_heartbeat": set(),
    "task_submit_result": set(),
}
OPTIONAL_KEYS = {
    "bbs_post_message": {"parent_id"},
}
THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)
LFM2_BLOCK = re.compile(
    r"<\|tool_call_start\|>\s*(.*?)\s*<\|tool_call_end\|>",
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
    if not REQUIRED_KEYS[name] <= keys or not keys <= (REQUIRED_KEYS[name] | OPTIONAL_KEYS.get(name, set())):
        raise ValueError("TOOL_ARGUMENT_KEYS_INVALID")
    if name in {"bbs_post_message", "bbs_reply_to_parent"}:
        if not isinstance(arguments.get("body"), str) or not arguments["body"].strip():
            raise ValueError("BBS_BODY_MUST_BE_STRING")
    if name == "bbs_post_message":
        parent_id = arguments.get("parent_id")
        if parent_id is not None and (isinstance(parent_id, bool) or not isinstance(parent_id, int) or parent_id <= 0):
            raise ValueError("BBS_PARENT_ID_MUST_BE_POSITIVE_INTEGER")
    if name == "calculator":
        if any(isinstance(arguments.get(key), bool) or not isinstance(arguments.get(key), int) for key in ("a", "b")):
            raise ValueError("CALCULATOR_ARGUMENTS_MUST_BE_INTEGERS")
    return {"name": name, "arguments": arguments}


def _parse_pythonic(block: str, allowed: set[str]) -> list[dict[str, Any]]:
    """Parse LFM2's [tool_name(key=literal)] form with Python AST, never eval."""
    node = ast.parse(block.strip(), mode="eval").body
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
            arguments[keyword.arg] = ast.literal_eval(keyword.value)
        calls.append(_normalise(item.func.id, arguments, allowed))
    return calls


def extract_tool_calls(message: dict[str, Any], allowed: set[str] | None = None) -> list[dict[str, Any]]:
    """Return validated {name, arguments} records or an empty list.

    Handles native Ollama message.tool_calls, LFM2 special-token Pythonic calls,
    an exact JSON {name, parameters|arguments} fallback, and an unnamed exact
    argument object only when a single exposed allowlisted tool schema matches.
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

    blocks = LFM2_BLOCK.findall(content)
    if blocks:
        calls: list[dict[str, Any]] = []
        for block in blocks:
            calls.extend(_parse_pythonic(block, allowed))
        return calls

    try:
        payload = json.loads(content)
    except (json.JSONDecodeError, TypeError):
        # LFM2.5 may finish a one-call JSON array after closing the call object
        # but omit only the outer array delimiter. Repair that one delimiter
        # only; json.loads and the allowlist still validate the complete value.
        trimmed = content.rstrip()
        if trimmed.startswith("[") and trimmed.endswith("}"):
            try:
                payload = json.loads(trimmed + "]")
            except json.JSONDecodeError:
                return []
        else:
            return []

    if isinstance(payload, list):
        calls = []
        for item in payload:
            if not isinstance(item, dict) or "name" not in item:
                raise ValueError("JSON_TOOL_CALL_ARRAY_ENTRY_INVALID")
            args = item.get("parameters", item.get("arguments", {}))
            calls.append(_normalise(item["name"], args, allowed))
        return calls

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
        # Some single-tool prompts return only the argument object. Infer the
        # tool only when one exposed allowlisted schema matches exactly.
        matches = [
            name for name in allowed
            if REQUIRED_KEYS.get(name, set()) <= set(payload)
            and set(payload) <= (REQUIRED_KEYS.get(name, set()) | OPTIONAL_KEYS.get(name, set()))
        ]
        if len(matches) == 1:
            return [_normalise(matches[0], payload, allowed)]
        raise ValueError("JSON_TOOL_NAME_REQUIRED_OR_AMBIGUOUS")
    return []
