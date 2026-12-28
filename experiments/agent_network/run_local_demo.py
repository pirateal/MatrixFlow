"""Run a local MatrixFlow CPU agent against a llama.cpp server.

This demo enables only system.inspect (read-only CPU/runtime metadata).
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from dispatcher import ToolDispatcher
from llm_client import OpenAICompatibleClient
from orchestrator import AgentOrchestrator
from system_inspect import SystemInspectExecutor
from tool_catalog import TOOL_REGISTRY
from worker import Worker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MatrixFlow local CPU agent demo")
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("MATRIXFLOW_LLM_ENDPOINT", "http://127.0.0.1:8080"),
        help="llama.cpp server base URL (default: localhost:8080)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=120,
        help="inference request timeout in seconds (default: 120)",
    )
    parser.add_argument(
        "--scope",
        choices=("cpu", "runtime"),
        default=None,
        help="optional deterministic inspection scope hint; model still chooses tools",
    )
    parser.add_argument(
        "prompt",
        nargs="*",
        help="request text; if omitted, read one line from stdin",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    prompt = " ".join(args.prompt).strip()
    if not prompt:
        if sys.stdin.isatty():
            prompt = input("MatrixFlow task> ").strip()
        else:
            prompt = sys.stdin.read(16 * 1024).strip()
    if not prompt:
        print("No prompt supplied.", file=sys.stderr)
        return 2

    try:
        client = OpenAICompatibleClient(
            base_url=args.endpoint,
            timeout_seconds=args.timeout,
        )
        worker = Worker(
            worker_id="local-cpu-worker",
            executor=SystemInspectExecutor(),
        )
        dispatcher = ToolDispatcher(worker, TOOL_REGISTRY)
        agent = AgentOrchestrator(client, dispatcher)
        result = agent.run([{
            "role": "user",
            "content": prompt,
        }])
    except (ValueError, OSError, RuntimeError) as exc:
        print("MatrixFlow demo failed: %s" % exc, file=sys.stderr)
        return 1

    print(result.get("content") or "")
    print("\n--- MatrixFlow run summary ---")
    print(json.dumps({
        "rounds_used": result["rounds_used"],
        "tool_calls_executed": result["tool_calls_executed"],
        "worker_id": worker.worker_id,
        "enabled_capabilities": ["system.inspect"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
