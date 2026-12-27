#!/usr/bin/env python3
"""Run a local CPU baseline and a four-RPC-device llama.cpp inference test."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone


MODEL_REPO = "ggml-org/gemma-3-1b-it-GGUF"
MODEL_REVISION = "f9c28bc"
MODEL_FILE = "gemma-3-1b-it-Q4_K_M.gguf"
MODEL_URL = (
    "https://huggingface.co/"
    + MODEL_REPO
    + "/resolve/"
    + MODEL_REVISION
    + "/"
    + MODEL_FILE
    + "?download=true"
)
PROMPT = (
    "Explain in one short paragraph how four computers can cooperate "
    "to run one language model."
)


def run_command(command: list[str], env: dict[str, str], log_path: pathlib.Path,
                timeout_seconds: int) -> dict:
    started = time.perf_counter()
    try:
        result = subprocess.run(
            command,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            timeout=timeout_seconds,
            check=False,
        )
        output = result.stdout or ""
        return_code = result.returncode
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        return_code = 124
        timed_out = True
        output += "\nMATRIXFLOW_PROCESS_TIMEOUT\n"
    elapsed = time.perf_counter() - started
    log_path.write_text(output)
    prompt_match = re.search(
        r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*"
        r"(?:tokens|runs)\s*\(\s*([0-9.]+)\s*ms per token,\s*"
        r"([0-9.]+)\s*tokens per second",
        output,
        flags=re.IGNORECASE,
    )
    eval_match = re.search(
        r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*"
        r"(?:tokens|runs)\s*\(\s*([0-9.]+)\s*ms per token,\s*"
        r"([0-9.]+)\s*tokens per second",
        output,
        flags=re.IGNORECASE,
    )
    # llama-cli's interactive summary is the fallback used by the local CPU baseline.
    # The RPC run emits the more detailed prompt/eval timing lines parsed above.
    interactive_match = re.search(
        r"\[\s*Prompt:\s*([0-9]+(?:\.[0-9]+)?)\s*t/s\s*\|\s*"
        r"Generation:\s*([0-9]+(?:\.[0-9]+)?)\s*t/s\s*\]",
        output,
        flags=re.IGNORECASE,
    )
    return {
        "return_code": return_code,
        "timed_out": timed_out,
        "wall_seconds": round(elapsed, 3),
        "prompt_eval_ms": float(prompt_match.group(1)) if prompt_match else None,
        "prompt_tokens_per_second": (float(prompt_match.group(4)) if prompt_match else
                                      float(interactive_match.group(1)) if interactive_match else None),
        "decode_eval_ms": float(eval_match.group(1)) if eval_match else None,
        "generated_tokens": int(eval_match.group(2)) if eval_match else None,
        "decode_tokens_per_second": (float(eval_match.group(4)) if eval_match else
                                     float(interactive_match.group(2)) if interactive_match else None),
        "prompt_metrics_source": ("llama_print_timings" if prompt_match else
                                  "llama_cli_interactive_summary" if interactive_match else None),
        "decode_metrics_source": ("llama_print_timings" if eval_match else
                                  "llama_cli_interactive_summary" if interactive_match else None),
        "log_file": str(log_path),
        "log_bytes": log_path.stat().st_size,
    }


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama-cli", required=True)
    parser.add_argument("--model-dir", default="model-cache")
    parser.add_argument("--output-dir", default="rpc-results")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--predict", type=int, default=24)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--rpc", required=True,
                        help="Comma-separated four RPC endpoints in device order.")
    args = parser.parse_args()

    output_dir = pathlib.Path(args.output_dir)
    model_dir = pathlib.Path(args.model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / MODEL_FILE
    status = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "FAIL",
        "llama_cpp_model_repo": MODEL_REPO,
        "llama_cpp_model_revision": MODEL_REVISION,
        "model_file": MODEL_FILE,
        "rpc_endpoints": args.rpc.split(","),
        "requested_server_threads_per_runner": args.threads,
        "baseline_threads": args.threads,
        "distributed_client_threads": 1,
        "requested_generation_tokens": args.predict,
    }

    try:
        if not pathlib.Path(args.llama_cli).is_file():
            raise FileNotFoundError(f"llama-cli not found: {args.llama_cli}")

        if not model_path.is_file() or model_path.stat().st_size < 750_000_000:
            download_log = output_dir / "model-download.log"
            command = [
                "curl", "-fL", "--retry", "4", "--retry-all-errors",
                "--retry-delay", "2", MODEL_URL, "-o", str(model_path),
            ]
            downloaded = run_command(command, dict(__import__("os").environ),
                                     download_log, args.timeout)
            if downloaded["return_code"] != 0:
                raise RuntimeError("Model download failed; inspect model-download.log")
        if model_path.stat().st_size < 750_000_000:
            raise RuntimeError(
                f"Model file is unexpectedly small: {model_path.stat().st_size} bytes"
            )

        model_hash = sha256_file(model_path)
        status["model_bytes"] = model_path.stat().st_size
        status["model_sha256"] = model_hash
        status["model_url"] = MODEL_URL
        base_command = [
            args.llama_cli,
            "-m", str(model_path),
            "-p", PROMPT,
            "-n", str(args.predict),
            "-c", "512",
            "--temp", "0",
            "--no-display-prompt",
        ]

        import os
        base_env = dict(os.environ)
        base_env["OMP_NUM_THREADS"] = str(args.threads)
        base_env["OPENBLAS_NUM_THREADS"] = str(args.threads)
        base_env["MKL_NUM_THREADS"] = str(args.threads)
        base_env["GGML_RPC_DEBUG"] = "0"

        baseline_command = base_command + [
            "-t", str(args.threads),
            "-ngl", "0",
        ]
        baseline = run_command(
            baseline_command, base_env, output_dir / "single-runner.log",
            args.timeout,
        )
        status["single_runner_baseline"] = baseline
        if baseline["return_code"] != 0:
            raise RuntimeError("Single-runner CPU baseline failed")

        distributed_env = dict(base_env)
        distributed_env["OMP_NUM_THREADS"] = "1"
        distributed_env["OPENBLAS_NUM_THREADS"] = "1"
        distributed_env["MKL_NUM_THREADS"] = "1"
        distributed_env["GGML_RPC_DEBUG"] = "2"
        distributed_command = base_command + [
            "-t", "1",
            "-ngl", "99",
            "--rpc", args.rpc,
            "--tensor-split", "1,1,1,1",
            "-lv", "5",
        ]
        distributed = run_command(
            distributed_command, distributed_env,
            output_dir / "four-runner-rpc.log", args.timeout,
        )
        status["four_runner_rpc"] = distributed
        rpc_log = pathlib.Path(distributed["log_file"]).read_text(errors="replace")
        # Preserve the actual assistant response in the JSON artifact as well as the raw log.
        parsed_message = re.search(r"Parsed message:\s*(\{.*\})", rpc_log)
        if parsed_message:
            try:
                response = json.loads(parsed_message.group(1))
                response_text = response.get("content")
                if isinstance(response_text, str):
                    status["generated_text"] = response_text
                    status["generated_text_characters"] = len(response_text)
            except json.JSONDecodeError:
                status["generated_text_parse_warning"] = "Could not decode llama-cli Parsed message JSON"
        endpoints_seen = {
            endpoint: endpoint in rpc_log for endpoint in args.rpc.split(",")
        }
        status["rpc_endpoints_seen_in_client_log"] = endpoints_seen
        if distributed["return_code"] != 0:
            raise RuntimeError("Four-runner RPC inference process failed")
        if not status.get("generated_tokens"):
            raise RuntimeError("RPC inference exited without a parsed generated-token count")
        if not status.get("generated_text"):
            raise RuntimeError("RPC inference produced no captured assistant response text")
        missing = [endpoint for endpoint, seen in endpoints_seen.items() if not seen]
        if missing:
            raise RuntimeError(
                "The client log did not show all four RPC endpoints: "
                + ", ".join(missing)
            )

        status["status"] = "PASS"
        status["interpretation"] = (
            "The same GGUF model completed a local CPU baseline and a four-device "
            "RPC inference request. Worker-side GRAPH_COMPUTE evidence is checked "
            "separately by each runner job."
        )
    except Exception as exc:
        status["status"] = "FAIL"
        status["error"] = str(exc)
        status["traceback"] = traceback.format_exc()

    status_path = output_dir / "status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status, indent=2))
    if status["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
