#!/usr/bin/env python3
"""Verify LFM2.5 returns a structured Ollama tool call on a runner."""
import json
import os
import urllib.request

model = os.environ.get("OLLAMA_MODEL", "lfm2.5:8b")
url = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")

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
        },
    },
}
runner = os.environ["MATRIXFLOW_AGENT_ID"]
proof = "MATRIXFLOW_TOOL_CALL_VERIFIED"
payload = {
    "model": model,
    "messages": [
        {"role": "system", "content": (
            "You are a tool-calling agent. You must call the supplied function "
            "exactly once. Do not answer in prose."
        )},
        {"role": "user", "content": (
            f"Call matrixflow_runner_probe with runner={runner} and "
            f"proof={proof}. Do not merely describe the call."
        )},
    ],
    "tools": [tool],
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
if len(calls) != 1:
    raise SystemExit("FAIL: expected one structured tool call; got " + repr(message))

function = calls[0].get("function") or {}
arguments = function.get("arguments") or {}
if isinstance(arguments, str):
    arguments = json.loads(arguments)
if function.get("name") != "matrixflow_runner_probe":
    raise SystemExit("FAIL: unexpected function " + repr(function.get("name")))
if arguments.get("runner") != runner or arguments.get("proof") != proof:
    raise SystemExit("FAIL: wrong tool arguments " + repr(arguments))

print(json.dumps({
    "status": "passed",
    "agent": runner,
    "model": model,
    "tool": function["name"],
    "arguments": arguments,
    "prompt_tokens": result.get("prompt_eval_count"),
    "completion_tokens": result.get("eval_count"),
    "generation_tokens_per_second": (
        round(result["eval_count"] / (result["eval_duration"] / 1e9), 2)
        if result.get("eval_count") and result.get("eval_duration") else None
    ),
}, sort_keys=True))
