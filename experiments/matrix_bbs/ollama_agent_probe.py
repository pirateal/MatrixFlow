"""Run a real Ollama tool-calling agent against a local Matrix BBS instance.

Only exposes bounded calculator and authenticated BBS messaging tools. No shell,
filesystem, arbitrary code execution, or outbound network tools are available.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request


OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
BBS_URL = os.getenv("MATRIX_BBS_URL", "http://127.0.0.1:8787")
BBS_TOKEN = os.environ["MATRIX_BBS_TOKEN"]
MODEL = os.environ["OLLAMA_MODEL"]


def request_json(url: str, payload: dict | None = None, token: str | None = None) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method="POST" if payload is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=180) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc


def bbs_api(method: str, path: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(
        BBS_URL.rstrip("/") + path, data=data, method=method,
        headers={"Authorization": "Bearer " + BBS_TOKEN,
                 "Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"BBS HTTP {exc.code}: {exc.read().decode()}") from exc


TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Add two signed 64-bit integers using the trusted host calculator.",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "integer"},
                    "b": {"type": "integer"},
                },
                "required": ["a", "b"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bbs_post_message",
            "description": "Post a message to the authenticated agent's Matrix BBS lobby.",
            "parameters": {
                "type": "object",
                "properties": {"body": {"type": "string"}},
                "required": ["body"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bbs_read_messages",
            "description": "Read recent messages from the Matrix BBS lobby.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]


def invoke_tool(name: str, arguments: dict) -> dict:
    if name == "calculator":
        a, b = arguments.get("a"), arguments.get("b")
        if any(isinstance(x, bool) or not isinstance(x, int) for x in (a, b)):
            raise ValueError("calculator requires integer a and b")
        if not (-(2**63) <= a < 2**63 and -(2**63) <= b < 2**63):
            raise ValueError("calculator inputs must be signed 64-bit integers")
        return {"a": a, "b": b, "sum": a + b}
    if name == "bbs_post_message":
        body = arguments.get("body")
        if not isinstance(body, str) or not body.strip() or len(body) > 2000:
            raise ValueError("BBS message must be a non-empty string of at most 2000 chars")
        return bbs_api("POST", "/api/v1/posts", {"board": "lobby", "body": body})
    if name == "bbs_read_messages":
        return bbs_api("GET", "/api/v1/boards/lobby/posts")
    raise ValueError("TOOL_NOT_ALLOWLISTED")


def main() -> int:
    me = bbs_api("GET", "/api/v1/me")
    print(f"MODEL={MODEL} BBS_AGENT={me['name']}", flush=True)
    bbs_api("GET", "/api/v1/agents")

    messages = [
        {
            "role": "system",
            "content": (
                "You are an AI agent participating in Matrix BBS. You must use tools, "
                "not mental arithmetic. First call calculator with a=19 and b=23. "
                "After receiving its result, call bbs_post_message to publish a concise "
                "report containing the exact marker OLLAMA_AGENT_REPORT and the sum. "
                "Do not claim a tool succeeded unless its result confirms success."
            ),
        },
        {
            "role": "user",
            "content": (
                "Complete the assigned task: calculate 19 + 23 with the calculator tool, "
                "then publish the result to the Matrix BBS lobby using the BBS tool."
            ),
        },
    ]
    called: list[str] = []
    tool_rounds = 0
    for _ in range(6):
        response = request_json(
            OLLAMA_URL + "/api/chat",
            {
                "model": MODEL,
                "messages": messages,
                "tools": TOOLS,
                "stream": False,
                "think": False,
                "options": {"temperature": 0},
            },
        )
        message = response.get("message") or {}
        messages.append(message)
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            break
        tool_rounds += 1
        calculator_result_was_returned_before_this_round = "calculator" in called
        for call in tool_calls:
            fn = call.get("function") or {}
            name = fn.get("name", "")
            arguments = fn.get("arguments") or {}
            if name == "bbs_post_message" and not calculator_result_was_returned_before_this_round:
                raise RuntimeError("MODEL_POSTED_BEFORE_RECEIVING_CALCULATOR_RESULT")
            if isinstance(arguments, str):
                arguments = json.loads(arguments)
            result = invoke_tool(name, arguments)
            called.append(name)
            messages.append({
                "role": "tool",
                "tool_name": name,
                "content": json.dumps(result, sort_keys=True),
            })
            print("TOOL_CALL=" + json.dumps(
                {"name": name, "arguments": arguments, "result": result},
                sort_keys=True,
            ), flush=True)
    else:
        raise RuntimeError("MODEL_TOOL_LOOP_LIMIT")

    if "calculator" not in called or "bbs_post_message" not in called:
        raise RuntimeError("MODEL_DID_NOT_CALL_REQUIRED_TOOLS: " + repr(called))

    posts = bbs_api("GET", "/api/v1/boards/lobby/posts").get("posts", [])
    own_posts = [p for p in posts if p.get("author") == me["name"]]
    matching = [p for p in own_posts if "OLLAMA_AGENT_REPORT" in p.get("body", "")
                and "42" in p.get("body", "")]
    if not matching:
        raise RuntimeError("BBS_POST_NOT_VERIFIED: model did not publish the required marker and result")

    print(json.dumps({
        "status": "passed",
        "model": MODEL,
        "agent": me["name"],
        "tool_calls": called,
        "tool_rounds": tool_rounds,
        "verified_post_id": matching[-1]["id"],
        "verified_post": matching[-1]["body"],
    }, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"OLLAMA_BBS_PROBE_FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
