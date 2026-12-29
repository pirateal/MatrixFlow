#!/usr/bin/env python3
"""Verify LFM2.5 produces a validated function call via native or JSON fallback."""
import json
import os
import urllib.request

model = os.environ.get("OLLAMA_MODEL", "lfm2.5:8b")
url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
runner = os.environ["MATRIXFLOW_AGENT_ID"]
proof = "MATRIXFLOW_TOOL_CALL_VERIFIED"

tool = {
    "type": "function",
    "function": {
        "name": "matrixflow_runner_probe",
        "description": "Return the supplied runner identity and proof string.",
        "parameters": {
            "type": "object",
            "properties": {
                "runner": {"type": "string"},
                "proof": {"type": "string"},
            },
            "required": ["runner", "proof"],
            "additionalProperties": False,
        },
    },
}
payload = {
    "model": model,
    "messages": [
        {"role": "system", "content": (
            "Select and invoke the supplied function. Return only its name and "
            "arguments in the required JSON format. Never describe a call."
        )},
        {"role": "user", "content": (
            f"Invoke matrixflow_runner_probe now with runner={runner} "
            f"and proof={proof}."
        )},
    ],
    "tools": [tool],
    "format": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "enum": ["matrixflow_runner_probe"]},
            "arguments": {
                "type": "object",
                "properties": {
                    "runner": {"type": "string"},
                    "proof": {"type": "string"},
                },
                "required": ["runner", "proof"],
                "additionalProperties": False,
            },
        },
        "required": ["name", "arguments"],
        "additionalProperties": False,
    },
    "stream": False,
    "think": False,
    "options": {"temperature": 0, "num_ctx": 4096, "num_thread": 4},
}
request = urllib.request.Request(
    url + "/api/chat",
    data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)
with urllib.request.urlopen(request, timeout=240) as response:
    result = json.loads(response.read())

message = result.get("message") or {}
calls = message.get("tool_calls") or []
if calls:
    function = calls[0].get("function") or {}
    name = function.get("name")
    arguments = function.get("arguments") or {}
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
else:
    # Ollama/LFM2.5 may satisfy the constrained schema as JSON content.
    envelope = json.loads(message.get("content") or "{}")
    name = envelope.get("name")
    arguments = envelope.get("arguments") or {}

if name != "matrixflow_runner_probe":
    raise SystemExit("FAIL: unexpected function name " + repr(name))
if arguments != {"runner": runner, "proof": proof}:
    raise SystemExit("FAIL: incorrect or incomplete arguments " + repr(arguments))

print(json.dumps({
    "status": "passed",
    "agent": runner,
    "model": model,
    "tool": name,
    "arguments": arguments,
    "transport": "native_tool_call" if calls else "constrained_json_adapter",
    "prompt_tokens": result.get("prompt_eval_count"),
    "completion_tokens": result.get("eval_count"),
    "generation_tokens_per_second": (
        round(result["eval_count"] / (result["eval_duration"] / 1e9), 2)
        if result.get("eval_count") and result.get("eval_duration") else None
    ),
}, sort_keys=True))
