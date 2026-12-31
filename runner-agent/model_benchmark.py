#!/usr/bin/env python3
"""Measure local Ollama generation speed using Ollama's own timing counters."""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import statistics
import time
import urllib.error
import urllib.request


def generate(base_url: str, model: str, prompt: str, num_predict: int) -> dict:
    payload = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "keep_alive": "5m",
        "options": {
            "num_ctx": 4096,
            "num_predict": num_predict,
            "temperature": 0,
        },
    }
    request = urllib.request.Request(
        base_url.rstrip("/") + "/api/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        value = json.loads(response.read())
    if value.get("done") is not True:
        raise RuntimeError("Ollama generation did not complete: " + json.dumps(value)[:500])
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="matrixflow-agent")
    parser.add_argument("--output", default="agent-output/model-benchmark.json")
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--num-predict", type=int, default=160)
    args = parser.parse_args()

    base_url = os.environ.get("OLLAMA_HOST", "127.0.0.1:11434")
    if not base_url.startswith(("http://", "https://")):
        base_url = "http://" + base_url
    prompt = (
        "Write a detailed but concise technical explanation of how a distributed "
        "task ledger coordinates independent workers. Use complete sentences, "
        "include practical implementation details, and continue until you have "
        "provided a substantial answer. Do not stop after an introductory sentence."
    )

    # Warm the model separately so load time does not contaminate steady-state TPS.
    warmup = generate(base_url, args.model, "Reply with exactly WARM", 8)
    trials = []
    for index in range(args.runs):
        started = time.perf_counter()
        result = generate(base_url, args.model, prompt, args.num_predict)
        wall_seconds = time.perf_counter() - started
        eval_count = int(result.get("eval_count", 0))
        eval_duration = int(result.get("eval_duration", 0))
        prompt_count = int(result.get("prompt_eval_count", 0))
        prompt_duration = int(result.get("prompt_eval_duration", 0))
        if eval_count <= 0 or eval_duration <= 0:
            raise RuntimeError("Ollama response is missing generation timing counters: " + json.dumps(result)[:1000])
        trials.append({
            "trial": index + 1,
            "generated_tokens": eval_count,
            "generation_seconds": eval_duration / 1_000_000_000,
            "generation_tokens_per_second": eval_count / (eval_duration / 1_000_000_000),
            "prompt_tokens": prompt_count,
            "prompt_seconds": prompt_duration / 1_000_000_000,
            "prompt_tokens_per_second": (
                prompt_count / (prompt_duration / 1_000_000_000) if prompt_duration > 0 else None
            ),
            "load_seconds": int(result.get("load_duration", 0)) / 1_000_000_000,
            "wall_seconds": wall_seconds,
            "response_chars": len(result.get("response", "")),
        })

    generation_rates = [row["generation_tokens_per_second"] for row in trials]
    prompt_rates = [row["prompt_tokens_per_second"] for row in trials if row["prompt_tokens_per_second"] is not None]
    report = {
        "agent": os.environ.get("AGENT_ID", "unknown"),
        "model": args.model,
        "source_model": "maternion/ling-3.0-tiny:8b",
        "ollama_host": base_url,
        "cpu": platform.processor() or platform.machine(),
        "platform": platform.platform(),
        "benchmark": {
            "runs": args.runs,
            "num_predict": args.num_predict,
            "context": 4096,
            "warmup_generated_tokens": int(warmup.get("eval_count", 0)),
            "method": "Ollama eval_count / eval_duration; load excluded from steady-state generation TPS",
        },
        "generation_tokens_per_second_median": statistics.median(generation_rates),
        "generation_tokens_per_second_mean": statistics.mean(generation_rates),
        "prompt_tokens_per_second_median": statistics.median(prompt_rates) if prompt_rates else None,
        "trials": trials,
        "measured_at_unix": time.time(),
    }
    target = pathlib.Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "agent": report["agent"],
        "model": report["model"],
        "generation_tokens_per_second_median": report["generation_tokens_per_second_median"],
        "prompt_tokens_per_second_median": report["prompt_tokens_per_second_median"],
        "generated_tokens_per_trial": [row["generated_tokens"] for row in trials],
        "output": str(target),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
