#!/usr/bin/env python3
"""Authenticated OpenAI-compatible gateway for one MatrixFlow Ollama worker."""
from __future__ import annotations

import hmac
import json
import os
import time
import uuid

from aiohttp import ClientSession, web

MODEL = os.environ.get("OLLAMA_MODEL", "lfm2.5:8b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
API_KEY = os.environ["MATRIXFLOW_API_KEY"]
THREADS = int(os.environ.get("OLLAMA_NUM_THREADS", "4"))
CONTEXT = int(os.environ.get("OLLAMA_NUM_CTX", "4096"))


@web.middleware
async def authentication(request: web.Request, handler):
    if request.path == "/health":
        return await handler(request)
    supplied = request.headers.get("Authorization", "")
    expected = "Bearer " + API_KEY
    if not hmac.compare_digest(supplied, expected):
        return web.json_response(
            {"error": {"message": "unauthorized", "type": "authentication_error"}},
            status=401,
            headers={"WWW-Authenticate": "Bearer"},
        )
    return await handler(request)


def openai_tools_to_ollama(tools):
    converted = []
    for item in tools or []:
        if item.get("type") != "function":
            continue
        fn = item.get("function") or {}
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            continue
        converted.append({
            "type": "function",
            "function": {
                "name": name,
                "description": fn.get("description", ""),
                "parameters": fn.get("parameters") or {
                    "type": "object", "properties": {}
                },
            },
        })
    return converted


def normalize_tool_calls(calls):
    result = []
    for call in calls or []:
        fn = call.get("function") or {}
        args = fn.get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        result.append({
            "id": call.get("id") or "call_" + uuid.uuid4().hex[:16],
            "type": "function",
            "function": {
                "name": fn.get("name", ""),
                "arguments": json.dumps(args, separators=(",", ":")),
            },
        })
    return result


async def health(_request):
    return web.json_response({
        "ok": True,
        "service": "matrixflow-remote-agent",
        "model": MODEL,
        "threads": THREADS,
        "context": CONTEXT,
        "api": {"models": "/v1/models", "chat": "/v1/chat/completions"},
    })


async def models(_request):
    return web.json_response({
        "object": "list",
        "data": [{"id": MODEL, "object": "model", "owned_by": "matrixflow"}],
    })


async def chat_completions(request):
    try:
        body = await request.json()
    except Exception:
        return web.json_response({"error": {"message": "invalid JSON"}}, status=400)

    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return web.json_response(
            {"error": {"message": "messages must be a non-empty array",
                       "type": "invalid_request_error"}},
            status=400,
        )

    options = {
        "num_ctx": CONTEXT,
        "num_thread": THREADS,
    }
    for source, target in (
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
        ("repeat_penalty", "repeat_penalty"),
        ("seed", "seed"),
        ("num_predict", "num_predict"),
    ):
        if source in body:
            options[target] = body[source]
        elif isinstance(body.get("options"), dict) and source in body["options"]:
            options[target] = body["options"][source]

    payload = {
        "model": MODEL,
        "messages": messages,
        "stream": False,
        "think": False,
        "keep_alive": -1,
        "options": options,
    }
    tools = openai_tools_to_ollama(body.get("tools"))
    if tools:
        payload["tools"] = tools
        # LFM2.5 may narrate a proposed call instead of emitting Ollama's
        # native tool_calls. Constrain a fallback envelope to valid JSON;
        # the adapter validates the name and argument shape before exposing
        # it to OpenCode as a real function call.
        names = [item["function"]["name"] for item in tools]
        payload["format"] = {
            "type": "object",
            "properties": {
                "name": {"type": "string", "enum": names},
                "arguments": {"type": "object"},
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        }
        payload["messages"] = [
            {"role": "system", "content": (
                "Select and invoke an available function to perform the user's "
                "requested action. Return only the function name and its "
                "arguments in the required JSON format. Never describe a call."
            )},
            *messages,
        ]

    started = time.perf_counter()
    try:
        async with ClientSession() as session:
            async with session.post(
                OLLAMA_URL + "/api/chat", json=payload, timeout=None
            ) as upstream:
                data = await upstream.json()
                if upstream.status >= 400:
                    return web.json_response(
                        {"error": data}, status=upstream.status
                    )
    except Exception as exc:
        return web.json_response(
            {"error": {"message": str(exc), "type": "upstream_error"}},
            status=502,
        )

    message = data.get("message") or {}
    tool_calls = normalize_tool_calls(message.get("tool_calls"))
    content = message.get("content") or None
    if tools and not tool_calls and content:
        try:
            envelope = json.loads(content)
            name = envelope.get("name")
            args = envelope.get("arguments")
            allowed = {item["function"]["name"]: item["function"]["parameters"]
                       for item in tools}
            if name in allowed and isinstance(args, dict):
                schema = allowed[name]
                required = schema.get("required", [])
                properties = schema.get("properties", {})
                valid = all(key in args for key in required)
                valid = valid and all(
                    key in properties and
                    (properties[key].get("type") != "string" or isinstance(value, str)) and
                    (properties[key].get("type") != "integer" or isinstance(value, int)) and
                    (properties[key].get("type") != "number" or isinstance(value, (int, float))) and
                    (properties[key].get("type") != "boolean" or isinstance(value, bool)) and
                    (properties[key].get("type") != "object" or isinstance(value, dict)) and
                    (properties[key].get("type") != "array" or isinstance(value, list))
                    for key, value in args.items()
                )
                if valid:
                    tool_calls = normalize_tool_calls([{
                        "function": {"name": name, "arguments": args}
                    }])
                    content = None
        except (ValueError, TypeError, AttributeError):
            pass
    finish_reason = "tool_calls" if tool_calls else "stop"
    usage = {
        "prompt_tokens": data.get("prompt_eval_count", 0),
        "completion_tokens": data.get("eval_count", 0),
        "total_tokens": data.get("prompt_eval_count", 0) + data.get("eval_count", 0),
    }
    result = {
        "id": "chatcmpl-" + uuid.uuid4().hex,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": MODEL,
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": content,
                **({"tool_calls": tool_calls} if tool_calls else {}),
            },
            "finish_reason": finish_reason,
        }],
        "usage": usage,
        "matrixflow": {
            "total_seconds": round(time.perf_counter() - started, 3),
            "tokens_per_second": (
                round(data["eval_count"] / (data["eval_duration"] / 1e9), 2)
                if data.get("eval_count") and data.get("eval_duration") else None
            ),
        },
    }

    if not body.get("stream", False):
        return web.json_response(result)

    # OpenCode expects OpenAI-style SSE. The upstream inference is completed
    # before these chunks are emitted; this first version streams the response
    # envelope, not individual model tokens.
    response = web.StreamResponse(
        status=200,
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
    await response.prepare(request)

    async def emit(obj):
        await response.write(("data: " + json.dumps(obj) + "\n\n").encode())

    chunk_id = result["id"]
    await emit({
        "id": chunk_id, "object": "chat.completion.chunk",
        "created": result["created"], "model": MODEL,
        "choices": [{"index": 0, "delta": {"role": "assistant"},
                     "finish_reason": None}],
    })
    delta = {}
    if content:
        delta["content"] = content
    if tool_calls:
        delta["tool_calls"] = [
            {"index": i, "id": call["id"], "type": "function",
             "function": call["function"]}
            for i, call in enumerate(tool_calls)
        ]
    if delta:
        await emit({
            "id": chunk_id, "object": "chat.completion.chunk",
            "created": result["created"], "model": MODEL,
            "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
        })
    await emit({
        "id": chunk_id, "object": "chat.completion.chunk",
        "created": result["created"], "model": MODEL,
        "choices": [{"index": 0, "delta": {},
                     "finish_reason": finish_reason}],
        "usage": usage,
    })
    await response.write(b"data: [DONE]\n\n")
    return response


app = web.Application(
    middlewares=[authentication],
    client_max_size=8 * 1024 * 1024,
)
app.router.add_get("/health", health)
app.router.add_get("/v1/models", models)
app.router.add_post("/v1/chat/completions", chat_completions)

if __name__ == "__main__":
    print(
        f"MatrixFlow agent gateway model={MODEL} threads={THREADS} "
        "port=8080 (API key required)",
        flush=True,
    )
    web.run_app(app, host="127.0.0.1", port=8080, access_log=None)
