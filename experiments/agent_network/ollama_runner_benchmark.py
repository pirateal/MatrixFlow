#!/usr/bin/env python3
"""MatrixFlow Ollama throughput and native function-calling qualification."""
import json
import os
import time
import urllib.request
from pathlib import Path

BASE = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
MODEL = os.environ.get("OLLAMA_MODEL", "qwen3.5:4b")
OUT = Path(os.environ.get("REPORT_PATH", "ollama-benchmark.json"))


def post(path, payload):
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.loads(response.read())


def main():
    version_req = urllib.request.urlopen(BASE + "/api/version", timeout=10)
    version = json.loads(version_req.read()).get("version", "unknown")
    # Warm-up, then measure a fixed coding-oriented generation request.
    post("/api/chat", {
        "model": MODEL,
        "messages": [{"role": "user", "content": "Reply with exactly: MATRIXFLOW_READY"}],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 24},
    })
    started = time.perf_counter()
    generation = post("/api/chat", {
        "model": MODEL,
        "messages": [{"role": "user", "content":
            "Write a concise Python function named clamp that takes value, low, high "
            "and returns value bounded inclusively by low and high. Include no explanation."}],
        "stream": False,
        "options": {"temperature": 0, "num_predict": 160},
    })
    wall_seconds = time.perf_counter() - started
    msg = generation.get("message", {})
    eval_count = int(generation.get("eval_count", 0))
    eval_ns = int(generation.get("eval_duration", 0))
    prompt_count = int(generation.get("prompt_eval_count", 0))
    prompt_ns = int(generation.get("prompt_eval_duration", 0))

    tools = [{
        "type": "function",
        "function": {
            "name": "matrixflow_report_status",
            "description": "Return a fixed status record from the MatrixFlow test harness.",
            "parameters": {
                "type": "object",
                "properties": {"component": {"type": "string"}},
                "required": ["component"],
            },
        },
    }]
    tool_response = post("/api/chat", {
        "model": MODEL,
        "messages": [{"role": "user", "content":
            "Use the matrixflow_report_status tool to check component 'fp4-runtime'. "
            "Do not answer without calling the tool."}],
        "tools": tools,
        "stream": False,
        "options": {"temperature": 0},
    })
    tool_calls = tool_response.get("message", {}).get("tool_calls", [])
    selected = next((c for c in tool_calls
                     if c.get("function", {}).get("name") == "matrixflow_report_status"), None)
    tool_ok = False
    tool_result = None
    if selected:
        args = selected.get("function", {}).get("arguments", {})
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except json.JSONDecodeError:
                args = {}
        if args.get("component") == "fp4-runtime":
            # Only this fixed, harmless function is executable in this benchmark.
            tool_result = {"component": "fp4-runtime", "status": "PASS", "source": "test-harness"}
            followup = post("/api/chat", {
                "model": MODEL,
                "messages": [
                    {"role": "user", "content": "Check fp4-runtime using the tool."},
                    tool_response["message"],
                    {"role": "tool", "tool_name": "matrixflow_report_status",
                     "content": json.dumps(tool_result)},
                ],
                "stream": False,
                "options": {"temperature": 0, "num_predict": 96},
            })
            tool_ok = bool(followup.get("message", {}).get("content", "").strip())

    result = {
        "model": MODEL,
        "ollama_version": version,
        "generation": {
            "output_tokens": eval_count,
            "generation_tokens_per_second": round(eval_count / (eval_ns / 1e9), 3)
                if eval_ns else None,
            "prompt_tokens": prompt_count,
            "prompt_tokens_per_second": round(prompt_count / (prompt_ns / 1e9), 3)
                if prompt_ns else None,
            "wall_seconds": round(wall_seconds, 3),
            "load_seconds": round(generation.get("load_duration", 0) / 1e9, 3),
            "text": msg.get("content", ""),
        },
        "tool_call": {
            "requested": True,
            "tool_name_emitted": selected is not None,
            "arguments": selected.get("function", {}).get("arguments") if selected else None,
            "harness_execution": tool_result,
            "round_trip_response": tool_ok,
            "qualified": tool_ok,
        },
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not tool_ok:
        raise SystemExit("OLLAMA_TOOL_CALL_QUALIFICATION_FAILED")


if __name__ == "__main__":
    main()
