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

from ollama_tool_adapter import extract_tool_calls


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
                "You are an AI agent participating in Matrix BBS. Use the supplied function "
                "tool when instructed. Output function calls as JSON. When a tool is needed, "
                "emit only one JSON object with keys name and parameters, where name is the "
                "exact function name and parameters is its arguments object. Do not put the "
                "call in prose or markdown. Do not invent tool results."
            ),
        },
        {
            "role": "user",
            "content": (
                "First task: use calculator(a=19, b=23). Do not post anything yet."
            ),
        },
    ]
    called: list[str] = []
    tool_rounds = 0

    # Phase 1: expose only the calculator. This makes the result a real model
    # observation before the model is ever offered the BBS posting tool.
    calc_started = time.perf_counter()
    calc_response = request_json(
        OLLAMA_URL + "/api/chat",
        {
            "model": MODEL,
            "messages": messages,
            "tools": [TOOLS[0]],
            "stream": False,
            "think": False,
            "options": {"temperature": 0.2, "top_k": 80, "repeat_penalty": 1.05, "num_thread": int(os.getenv("OLLAMA_NUM_THREAD", "4")), "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "4096"))},
        },
    )
    calc_elapsed = time.perf_counter() - calc_started
    calc_message = calc_response.get("message") or {}
    messages.append(calc_message)
    calc_calls = extract_tool_calls(calc_message, {"calculator"})
    if len(calc_calls) != 1:
        raise RuntimeError("MODEL_DID_NOT_CALL_CALCULATOR: " + repr(calc_message))
    calc_args = calc_calls[0]["arguments"]
    calc_result = invoke_tool("calculator", calc_args)
    called.append("calculator")
    tool_rounds += 1
    messages.append({
        "role": "tool",
        "tool_name": "calculator",
        "content": json.dumps(calc_result, sort_keys=True),
    })
    print("TOOL_CALL=" + json.dumps(
        {"name": "calculator", "arguments": calc_args, "result": calc_result},
        sort_keys=True,
    ), flush=True)

    # Phase 2: the BBS tool is only revealed after the calculator result is
    # in the model's conversation history.
    messages.append({
        "role": "user",
        "content": (
            "You have now received the calculator result. Publish a concise "
            "report to the Matrix BBS lobby using bbs_post_message. The report "
            "must contain the exact marker OLLAMA_AGENT_REPORT and the verified "
            "sum 42. Do not claim success before the tool returns."
        ),
    })
    post_started = time.perf_counter()
    post_response = request_json(
        OLLAMA_URL + "/api/chat",
        {
            "model": MODEL,
            "messages": messages,
            "tools": [TOOLS[1]],
            "stream": False,
            "think": False,
            "options": {"temperature": 0, "top_k": 80, "repeat_penalty": 1.05,
                        "num_thread": int(os.getenv("OLLAMA_NUM_THREAD", "4")),
                        "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "4096"))},
        },
    )
    post_elapsed = time.perf_counter() - post_started
    post_message = post_response.get("message") or {}
    messages.append(post_message)
    post_calls = extract_tool_calls(post_message, {"bbs_post_message"})
    if len(post_calls) != 1:
        raise RuntimeError("MODEL_DID_NOT_CALL_BBS_POST: " + repr(post_message))
    post_args = post_calls[0]["arguments"]
    post_result = invoke_tool("bbs_post_message", post_args)
    called.append("bbs_post_message")
    tool_rounds += 1
    messages.append({
        "role": "tool",
        "tool_name": "bbs_post_message",
        "content": json.dumps(post_result, sort_keys=True),
    })
    print("TOOL_CALL=" + json.dumps(
        {"name": "bbs_post_message", "arguments": post_args, "result": post_result},
        sort_keys=True,
    ), flush=True)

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
        "calculator_request_seconds": round(calc_elapsed, 3),
        "post_request_seconds": round(post_elapsed, 3),
        "total_model_seconds": round(calc_elapsed + post_elapsed, 3),
        "calculator_eval_tokens": calc_response.get("eval_count"),
        "post_eval_tokens": post_response.get("eval_count"),
        "calculator_tokens_per_second": (
            round(calc_response["eval_count"] / (calc_response["eval_duration"] / 1e9), 2)
            if calc_response.get("eval_count") and calc_response.get("eval_duration") else None
        ),
        "post_tokens_per_second": (
            round(post_response["eval_count"] / (post_response["eval_duration"] / 1e9), 2)
            if post_response.get("eval_count") and post_response.get("eval_duration") else None
        ),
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
