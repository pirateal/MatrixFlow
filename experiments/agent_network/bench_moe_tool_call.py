"""Exercise a Q4 MoE model's OpenAI tool-call path through MatrixFlow.

The test only grants the read-only system.inspect capability. A tool call is
counted as successful only after MatrixFlow validates and dispatches it.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

from dispatcher import ToolDispatcher
from llm_client import ModelClientError, OpenAICompatibleClient
from system_inspect import SystemInspectExecutor
from tool_catalog import OPENAI_TOOLS, TOOL_REGISTRY
from worker import Worker


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MatrixFlow MoE tool-call benchmark")
    parser.add_argument("--endpoint", default=os.environ.get(
        "MATRIXFLOW_LLM_ENDPOINT", "http://127.0.0.1:8080"))
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--max-tokens", type=int, default=128)
    args = parser.parse_args(argv)
    if not 1 <= args.timeout <= 600 or not 16 <= args.max_tokens <= 512:
        print("timeout or max-tokens outside allowed range", file=sys.stderr)
        return 2

    client = OpenAICompatibleClient(
        base_url=args.endpoint, timeout_seconds=args.timeout)
    worker = Worker("deepseek-v2-lite-benchmark", SystemInspectExecutor())
    dispatcher = ToolDispatcher(worker, TOOL_REGISTRY)
    messages = [{
        "role": "user",
        "content": (
            "Call system.inspect exactly once with scope set to cpu. "
            "Do not answer from memory; use the tool."
        ),
    }]

    started = time.perf_counter()
    try:
        response, calls = client.chat_with_validated_tools(
            messages, OPENAI_TOOLS, TOOL_REGISTRY,
            tool_choice="required", temperature=0.0,
            max_tokens=args.max_tokens,
        )
        tool_request_seconds = time.perf_counter() - started
        if not calls:
            raise RuntimeError("model returned no validated tool calls")

        dispatched = []
        dispatch_started = time.perf_counter()
        for call in calls:
            result = dispatcher.dispatch(call)
            dispatched.append({
                "tool": call.name,
                "status": result.status,
                "output": result.output,
                "error": result.error,
            })
        dispatch_seconds = time.perf_counter() - dispatch_started
        if any(item["status"] != "success" for item in dispatched):
            raise RuntimeError("MatrixFlow rejected or failed a requested tool")

        assistant_message = response["choices"][0]["message"]
        followup_messages = messages + [assistant_message]
        for call, result in zip(calls, dispatched):
            followup_messages.append({
                "role": "tool",
                "tool_call_id": call.call_id,
                "content": json.dumps({
                    "status": result["status"],
                    "output": result["output"],
                    "error": result["error"],
                }, ensure_ascii=False),
            })

        final_started = time.perf_counter()
        final = client.chat(
            followup_messages, tools=OPENAI_TOOLS,
            tool_choice="none", temperature=0.0,
            max_tokens=args.max_tokens,
        )
        final_seconds = time.perf_counter() - final_started
        metrics = client.metrics_snapshot()
        report = {
            "benchmark": "deepseek_v2_lite_q4_moe_tool_call",
            "tool_call_validated": True,
            "tool_calls_dispatched": len(dispatched),
            "tool_results": dispatched,
            "tool_request_wall_seconds": tool_request_seconds,
            "tool_dispatch_wall_seconds": dispatch_seconds,
            "final_response_wall_seconds": final_seconds,
            "total_wall_seconds": time.perf_counter() - started,
            "prompt_tokens": metrics["prompt_tokens"],
            "completion_tokens": metrics["completion_tokens"],
            "server_decode_tokens_per_second": metrics["decode_tokens_per_second"],
            "end_to_end_completion_tokens_per_second": metrics["wall_tokens_per_second"],
            "model_http_requests": metrics["requests"],
            "final_response_characters": len(
                final["choices"][0].get("message", {}).get("content") or ""),
            "enabled_capabilities": ["system.inspect"],
        }
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0
    except (ValueError, OSError, RuntimeError, ModelClientError) as exc:
        print("MoE tool-call benchmark failed: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
