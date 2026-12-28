"""Measure local llama.cpp CPU/GPU token throughput through its chat API.

Warm-up requests are excluded. Reports server decode throughput when llama.cpp
returns timing counters and end-to-end generation throughput from HTTP latency.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from llm_client import ModelClientError, OpenAICompatibleClient


DEFAULT_PROMPT = (
    "Explain how CPU cache locality affects matrix multiplication. "
    "Give a concise technical answer with three practical points."
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MatrixFlow local LLM token speed test")
    parser.add_argument("--endpoint", default=os.environ.get(
        "MATRIXFLOW_LLM_ENDPOINT", "http://127.0.0.1:8080"))
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not 0 <= args.warmup <= 5 or not 1 <= args.iterations <= 20:
        print("warmup must be 0..5 and iterations must be 1..20", file=sys.stderr)
        return 2
    if not 1 <= args.max_tokens <= 2048:
        print("max-tokens must be 1..2048", file=sys.stderr)
        return 2
    try:
        client = OpenAICompatibleClient(
            base_url=args.endpoint, timeout_seconds=args.timeout)
        messages = [{"role": "user", "content": args.prompt}]
        print("MatrixFlow token speed test")
        print("Endpoint: %s" % args.endpoint)
        print("Warm-up: %d | measured runs: %d | max output tokens: %d" % (
            args.warmup, args.iterations, args.max_tokens))

        for index in range(args.warmup):
            client.chat(messages, temperature=0.0, max_tokens=args.max_tokens)
            print("Warm-up %d/%d complete" % (index + 1, args.warmup))

        client.reset_metrics()
        for index in range(args.iterations):
            response = client.chat(messages, temperature=0.0, max_tokens=args.max_tokens)
            message = response["choices"][0].get("message", {})
            content = message.get("content") or ""
            print("Run %d/%d: %d response characters" % (
                index + 1, args.iterations, len(content)))

        metrics = client.metrics_snapshot()
        print("\n--- Aggregate results ---")
        print(json.dumps(metrics, indent=2))
        if metrics["decode_tokens_per_second"] is None:
            print("Server decode rate unavailable; use wall_tokens_per_second as the measured fallback.")
        return 0
    except (ValueError, OSError, RuntimeError, ModelClientError) as exc:
        print("Token speed test failed: %s" % exc, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
