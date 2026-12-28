#!/usr/bin/env python3
"""Run and report a llama.cpp CPU/RPC distributed inference trial."""
import argparse
import json
import os
import pathlib
import re
import subprocess
import sys
import time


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
            + completed.stdout[-5000:]
        )
    return completed.stdout, elapsed


def parse_rate(output, label):
    patterns = [
        rf"{label}[^\n]*?\(\s*([0-9]+(?:\.[0-9]+)?)\s+tokens per second\s*\)",
        rf"{label}[^\n]*?([0-9]+(?:\.[0-9]+)?)\s+tokens per second",
    ]
    for pattern in patterns:
        match = re.search(pattern, output, re.IGNORECASE)
        if match:
            return float(match.group(1))
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rpc", required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--output-dir", default="runner-report")
    args = parser.parse_args()

    out = pathlib.Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = pathlib.Path(args.model)
    if not model.is_file():
        raise FileNotFoundError(model)

    inventory = {
        "node": os.uname().nodename,
        "logical_cpus": os.cpu_count(),
        "memory": memory_info(),
        "model_path": str(model),
        "model_size_bytes": model.stat().st_size,
        "rpc_servers": args.rpc.split(","),
    }
    (out / "inference-preflight.json").write_text(
        json.dumps(inventory, indent=2, sort_keys=True), encoding="utf-8"
    )

    cli = str(pathlib.Path(args.cli).resolve())
    devices_cmd = [cli, "--rpc", args.rpc, "--list-devices"]
    devices, devices_elapsed = run_capture(
        devices_cmd, 90, out / "devices.txt"
    )

    prompt = (
        "Explain how a distributed CPU cluster can run a language model larger "
        "than the RAM of any one computer. Give a concise technical answer."
    )
    command = [
        cli, "-m", str(model), "-ngl", "99", "--rpc", args.rpc,
        "-t", str(args.threads), "-c", str(args.context),
        "-b", "128", "-ub", "128", "-n", str(args.tokens),
        "--temp", "0.2", "--no-display-prompt", "--simple-io",
        "-p", prompt,
    ]
    print("RUNNING_DISTRIBUTED_INFERENCE " + json.dumps(command), flush=True)
    output, elapsed = run_capture(command, 2400, out / "inference.log")
    prompt_rate = parse_rate(output, "prompt eval time")
    generation_rate = parse_rate(output, "eval time")
    if generation_rate is None:
        # Preserve the raw log and fail rather than fabricate a token rate.
        raise RuntimeError(
            "llama.cpp completed but its generation token-rate line was not "
            "recognized; inspect inference.log"
        )

    report = {
        **inventory,
        "devices_list_seconds": round(devices_elapsed, 3),
        "devices_output": devices[-12000:],
        "inference_wall_seconds": round(elapsed, 3),
        "prompt_tokens_per_second": prompt_rate,
        "generation_tokens_per_second": generation_rate,
        "requested_generation_tokens": args.tokens,
        "context_size": args.context,
        "result": "PASS",
        "interpretation": (
            "RPC inference completed. Model weights/KV cache may be distributed "
            "across local and remote devices; inspect devices.txt and the llama "
            "log for actual placement and any fallback."
        ),
    }
    (out / "inference.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print("MATRIXFLOW_DISTRIBUTED_LLM_RESULT " +
          json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"DISTRIBUTED_LLM_BENCHMARK_FAILED: {type(exc).__name__}: {exc}",
              file=sys.stderr)
        raise
