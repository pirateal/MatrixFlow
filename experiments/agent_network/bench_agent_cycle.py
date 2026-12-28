"""Benchmark one complete MatrixFlow agent cycle against a local llama.cpp server.

Only the read-only system.inspect capability is enabled. The model proposes
tool calls; the existing dispatcher and worker policy remain in control.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from typing import Any

from dispatcher import ToolDispatcher
from llm_client import OpenAICompatibleClient
from orchestrator import AgentOrchestrator
from system_inspect import SystemInspectExecutor
from tool_catalog import TOOL_REGISTRY
from worker import Worker


DEFAULT_PROMPT = (
    "Use the system.inspect tool to inspect this worker's CPU and runtime, "
    "then summarize the results briefly."
)


class TimedModelClient:
    """Measure each model HTTP call without changing its request/response."""

    def __init__(self, client: OpenAICompatibleClient):
        self.client = client
        self.call_seconds: list[float] = []

    def _measure(self, fn: Any, *args: Any, **kwargs: Any) -> Any:
        started = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            self.call_seconds.append(time.perf_counter() - started)

    def chat_with_validated_tools(self, *args: Any, **kwargs: Any) -> Any:
        return self._measure(self.client.chat_with_validated_tools, *args, **kwargs)

    def chat(self, *args: Any, **kwargs: Any) -> Any:
        return self._measure(self.client.chat, *args, **kwargs)


class TimedDispatcher:
    """Measure time spent in MatrixFlow tool dispatch."""

    def __init__(self, dispatcher: ToolDispatcher):
        self.dispatcher = dispatcher
        self.call_seconds: list[float] = []

    def dispatch(self, call: Any) -> Any:
        started = time.perf_counter()
        try:
            return self.dispatcher.dispatch(call)
        finally:
            self.call_seconds.append(time.perf_counter() - started)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MatrixFlow end-to-end agent-cycle benchmark")
    parser.add_argument("--endpoint", default=os.environ.get(
        "MATRIXFLOW_LLM_ENDPOINT", "http://127.0.0.1:8080"))
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    return parser


def run_once(args: argparse.Namespace) -> dict[str, Any]:
    client = OpenAICompatibleClient(
        base_url=args.endpoint, timeout_seconds=args.timeout)
    timed_model = TimedModelClient(client)
    worker = Worker(worker_id="benchmark-cpu-worker",
                    executor=SystemInspectExecutor())
    timed_dispatcher = TimedDispatcher(
        ToolDispatcher(worker, TOOL_REGISTRY))
    agent = AgentOrchestrator(timed_model, timed_dispatcher)
    messages = [{"role": "user", "content": args.prompt}]

    started = time.perf_counter()
    result = agent.run(messages)
    wall_seconds = time.perf_counter() - started
    model_metrics = client.metrics_snapshot()
    completion_tokens = model_metrics["completion_tokens"]
    return {
        "wall_seconds": wall_seconds,
        "completion_tokens": completion_tokens,
        "prompt_tokens": model_metrics["prompt_tokens"],
        "end_to_end_completion_tokens_per_second": (
            completion_tokens / wall_seconds if completion_tokens and wall_seconds else None
        ),
        "model_http_calls": len(timed_model.call_seconds),
        "model_http_seconds": sum(timed_model.call_seconds),
        "model_http_call_seconds": timed_model.call_seconds,
        "tool_dispatch_calls": len(timed_dispatcher.call_seconds),
        "tool_dispatch_seconds": sum(timed_dispatcher.call_seconds),
        "tool_dispatch_call_seconds": timed_dispatcher.call_seconds,
        "server_decode_tokens_per_second": model_metrics["decode_tokens_per_second"],
        "server_wall_tokens_per_second": model_metrics["wall_tokens_per_second"],
        "rounds_used": result["rounds_used"],
        "tool_calls_executed": result["tool_calls_executed"],
        "response_characters": len(result.get("content") or ""),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 0 <= args.warmup <= 5 or not 1 <= args.iterations <= 20:
        print("warmup must be 0..5 and iterations must be 1..20", file=sys.stderr)
        return 2
    if not 1 <= args.max_tokens <= 2048 or not 1 <= args.timeout <= 600:
        print("max-tokens or timeout outside allowed range", file=sys.stderr)
        return 2

    try:
        for index in range(args.warmup):
            run_once(args)
            print("Warm-up %d/%d complete" % (index + 1, args.warmup))

        samples = [run_once(args) for _ in range(args.iterations)]
        rates = [s["end_to_end_completion_tokens_per_second"]
                 for s in samples if s["end_to_end_completion_tokens_per_second"] is not None]
        report = {
            "benchmark": "matrixflow_agent_cycle",
            "endpoint": args.endpoint,
            "warmup_runs": args.warmup,
            "measured_runs": args.iterations,
            "model": "server-configured",
            "enabled_capabilities": ["system.inspect"],
            "samples": samples,
            "summary": {
                "mean_end_to_end_completion_tokens_per_second": (
                    statistics.mean(rates) if rates else None
                ),
                "median_end_to_end_completion_tokens_per_second": (
                    statistics.median(rates) if rates else None
                ),
                "mean_wall_seconds": statistics.mean(
                    s["wall_seconds"] for s in samples),
                "mean_tool_dispatch_calls": statistics.mean(
                    s["tool_dispatch_calls"] for s in samples),
            },
            "interpretation": (
                "End-to-end rate includes model HTTP time, MatrixFlow orchestration, "
                "and tool dispatch. Server decode rate is reported separately."
            ),
        }
        print(json.dumps(report, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print("MatrixFlow agent-cycle benchmark failed: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
