#!/usr/bin/env python3
"""Four-node llama.cpp RPC benchmark for a Qwen3 MoE GGUF model."""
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
    "<|im_start|>system\n"
    "You are a concise technical assistant.\n"
    "<|im_end|>\n"
    "<|im_start|>user\n"
    "Explain how a four-server CPU cluster can host a language model "
    "larger than the RAM of any one server. Explain weight placement, "
    "expert routing, network overhead, and how to measure useful speed.\n"
    "<|im_end|>\n"
    "<|im_start|>assistant\n"
)


def memory_info():
    result = {}
    with open("/proc/meminfo", encoding="utf-8") as stream:
        for line in stream:
            key, value = line.split(":", 1)
            if key in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                result[key] = int(value.strip().split()[0]) * 1024
    return result


def read_text(path):
    try:
        return pathlib.Path(path).read_text(encoding="utf-8").strip()
    except (OSError, UnicodeError):
        return None


def cpu_limits():
    quota = read_text("/sys/fs/cgroup/cpu.max")
    cpuset = read_text("/sys/fs/cgroup/cpuset.cpus.effective")
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    return {"cpu_max": quota, "cpuset_effective": cpuset, "process_affinity_cpus": affinity}


def parse_rate(output, label):
    is_prompt = "prompt" in label.lower()
    markers = ("prompt eval time", "prompt") if is_prompt else ("eval time", "generation")
    for marker in markers:
        match = re.search(
            rf"{re.escape(marker)}[^\n]*?(?:\(\s*)?"
            rf"([0-9]+(?:\.[0-9]+)?)\s*(?:tokens per second|t/s)",
            output, re.IGNORECASE,
        )
        if match:
            return float(match.group(1))
    return None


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
            + completed.stdout[-8000:]
        )
    return completed.stdout, elapsed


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

    if not 1 <= args.threads <= 16:
        raise ValueError("threads must be between 1 and 16")
    if not 8 <= args.tokens <= 256 or not 128 <= args.context <= 8192:
        raise ValueError("tokens/context outside safe benchmark bounds")

    out = pathlib.Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = pathlib.Path(args.model)
    if not model.is_file():
        raise FileNotFoundError(model)

    digest = hashlib.sha256()
    with model.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)

    inventory = {
        "node": os.uname().nodename,
        "logical_cpus": os.cpu_count(),
        "cpu_limits": cpu_limits(),
        "memory": memory_info(),
        "model_path": str(model),
        "model_size_bytes": model.stat().st_size,
        "model_sha256": digest.hexdigest(),
        "rpc_servers": args.rpc.split(","),
        "requested_generation_tokens": args.tokens,
        "context_size": args.context,
        "threads": args.threads,
        "model_family": "Qwen3 MoE (30B total / approximately 3B active)",
        "quantization": "Q4_K_M",
    }
    (out / "inference-preflight.json").write_text(
        json.dumps(inventory, indent=2, sort_keys=True), encoding="utf-8"
    )

    cli = str(pathlib.Path(args.cli).resolve())
    devices, devices_elapsed = run_capture(
        [cli, "--rpc", args.rpc, "--list-devices"], 120, out / "devices.txt"
    )

    command = [
        cli, "-m", str(model), "-t", str(args.threads),
        "-c", str(args.context), "-b", "128", "-ub", "128",
        "-n", str(args.tokens), "--temp", "0", "--seed", "42",
        "--no-display-prompt", "--simple-io", "-p", PROMPT,
        "-ngl", "99", "--rpc", args.rpc,
    ]
    output, wall = run_capture(command, 2400, out / "distributed-moe.log")
    prompt_rate = parse_rate(output, "prompt eval time")
    decode_rate = parse_rate(output, "eval time")
    if decode_rate is None:
        raise RuntimeError("MoE inference completed but decode rate was not parsed")

    report = {
        **inventory,
        "devices_list_seconds": round(devices_elapsed, 3),
        "devices_output": devices[-24000:],
        "distributed": {
            "mode": "four-server MatrixFlow overlay with llama.cpp RPC",
            "wall_seconds": round(wall, 3),
            "prompt_tokens_per_second": prompt_rate,
            "decode_tokens_per_second": decode_rate,
            "remote_rpc_endpoint_count": len(args.rpc.split(",")),
        },
        "result": "PASS",
        "qualification": (
            "Generation and decode-rate parsing passed. Verify devices.txt and "
            "distributed-moe.log show all remote RPC devices receiving model "
            "buffers; endpoint reachability alone does not prove weight placement."
        ),
    }
    (out / "inference.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    print("MATRIXFLOW_QWEN3_MOE_RESULT " + json.dumps(report, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
