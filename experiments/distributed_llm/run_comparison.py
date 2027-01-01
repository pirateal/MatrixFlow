#!/usr/bin/env python3
"""Compare local CPU and MatrixFlow-overlay llama.cpp RPC inference."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import time


PROMPT = (
    "<start_of_turn>user\n"
    "Explain how a distributed CPU cluster can run a language model larger "
    "than the RAM of any one computer. Give a concise technical answer.\n"
    "<end_of_turn>\n<start_of_turn>model\n"
)


def memory_info():
    result = {}
    with open("/proc/meminfo", encoding="utf-8") as stream:
        for line in stream:
            key, value = line.split(":", 1)
            if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                result[key] = int(value.strip().split()[0]) * 1024
    return result


def run_capture(command, timeout, log_path):
    started = time.monotonic()
    completed = subprocess.run(
        command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        timeout=timeout, check=False,
    )
    elapsed = time.monotonic() - started
    pathlib.Path(log_path).write_text(completed.stdout, encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(
            f"command exited {completed.returncode}; see {log_path}\n"
            + completed.stdout[-6000:]
        )
    return completed.stdout, elapsed


def parse_rate(output, label):
    """Parse both current llama.cpp interactive summaries and legacy timings."""
    is_prompt = "prompt" in label.lower()
    markers = ("prompt eval time", "prompt") if is_prompt else ("eval time", "generation")
    for marker in markers:
        match = re.search(
            rf"{re.escape(marker)}[^\\n]*?(?:\\(\\s*)?"
            rf"([0-9]+(?:\\.[0-9]+)?)\\s*(?:tokens per second|t/s)",
            output, re.IGNORECASE,
        )
        if match:
            return float(match.group(1))
    return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rpc", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--output-dir", default="runner-report")
    args = parser.parse_args()

    out = pathlib.Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = pathlib.Path(args.model)
    if not model.is_file():
        raise FileNotFoundError(model)
    if not 1 <= args.tokens <= 256 or not 128 <= args.context <= 8192:
        raise ValueError("tokens/context outside safe benchmark bounds")

    digest = hashlib.sha256()
    with model.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    inventory = {
        "node": os.uname().nodename,
        "logical_cpus": os.cpu_count(),
        "memory": memory_info(),
        "model_path": str(model),
        "model_size_bytes": model.stat().st_size,
        "model_sha256": digest.hexdigest(),
        "rpc_servers": args.rpc.split(","),
        "requested_generation_tokens": args.tokens,
        "context_size": args.context,
    }
    (out / "inference-preflight.json").write_text(
        json.dumps(inventory, indent=2, sort_keys=True), encoding="utf-8"
    )

    cli = str(pathlib.Path(args.cli).resolve())
    devices, devices_elapsed = run_capture(
        [cli, "--rpc", args.rpc, "--list-devices"], 90, out / "devices.txt"
    )

    common = [
        cli, "-m", str(model), "-t", str(args.threads),
        "-c", str(args.context), "-b", "128", "-ub", "128",
        "-n", str(args.tokens), "--temp", "0", "--seed", "42",
        "--no-display-prompt", "--simple-io", "-p", PROMPT,
    ]
    baseline_command = common + ["-ngl", "0"]
    baseline_output, baseline_wall = run_capture(
        baseline_command, 1200, out / "baseline.log"
    )
    baseline_rate = parse_rate(baseline_output, "eval time")
    if baseline_rate is None:
        raise RuntimeError("baseline completed but decode rate was not parsed")

    distributed_command = common + ["-ngl", "99", "--rpc", args.rpc]
    distributed_output, distributed_wall = run_capture(
        distributed_command, 1800, out / "distributed.log"
    )
    distributed_prompt_rate = parse_rate(distributed_output, "prompt eval time")
    distributed_rate = parse_rate(distributed_output, "eval time")
    if distributed_rate is None:
        raise RuntimeError("distributed run completed but decode rate was not parsed")

    report = {
        **inventory,
        "devices_list_seconds": round(devices_elapsed, 3),
        "devices_output": devices[-16000:],
        "baseline": {
            "mode": "single-host CPU",
            "wall_seconds": round(baseline_wall, 3),
            "decode_tokens_per_second": baseline_rate,
        },
        "distributed": {
            "mode": "local plus remote llama.cpp RPC CPU devices",
            "wall_seconds": round(distributed_wall, 3),
            "prompt_tokens_per_second": distributed_prompt_rate,
            "decode_tokens_per_second": distributed_rate,
            "rpc_endpoint_count": len(args.rpc.split(",")),
        },
        "distributed_over_baseline_decode_ratio": round(
            distributed_rate / baseline_rate, 4
        ) if baseline_rate else None,
        "result": "PASS",
        "interpretation": (
            "Both inference modes generated output and decode rates were parsed. "
            "Inspect devices.txt and distributed.log to verify actual remote "
            "device placement; endpoint reachability alone is not proof of "
            "weight placement. Aggregate RAM is not shared memory."
        ),
    }
    (out / "inference.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print("MATRIXFLOW_HYPERCLOUD_AI_INFERENCE_RESULT " +
          json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
