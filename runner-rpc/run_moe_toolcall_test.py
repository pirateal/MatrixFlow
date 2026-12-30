#!/usr/bin/env python3
"""Four-worker Qwen3 MoE inference plus a real OpenAI-compatible tool-call round trip."""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import time
import traceback
import urllib.error
import urllib.request
from datetime import datetime, timezone


DEFAULT_REPO = "tensorblock/Qwen_Qwen3-30B-A3B-Instruct-2507-GGUF"
DEFAULT_FILE = "Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"
DEFAULT_MIN_BYTES = 18_000_000_000


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download_model(url: str, target: pathlib.Path, minimum: int,
                   log_path: pathlib.Path, timeout: int) -> dict:
    started = time.perf_counter()
    command = [
        "curl", "-fL", "--continue-at", "-", "--retry", "8",
        "--retry-all-errors", "--retry-delay", "3", url, "-o", str(target),
    ]
    last_time = started
    last_bytes = target.stat().st_size if target.exists() else 0
    with log_path.open("w") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        while proc.poll() is None:
            time.sleep(15)
            now = time.perf_counter()
            size = target.stat().st_size if target.exists() else 0
            rate = max(0, size - last_bytes) / max(0.001, now - last_time)
            print(
                f"MODEL_DOWNLOAD_PROGRESS bytes={size} "
                f"gib={size / 1024**3:.2f} rate_mib_s={rate / 1024**2:.2f} "
                f"elapsed_seconds={int(now - started)}",
                flush=True,
            )
            last_time, last_bytes = now, size
            if now - started > timeout:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                break
        rc = proc.wait()
    elapsed = time.perf_counter() - started
    size = target.stat().st_size if target.exists() else 0
    result = {
        "return_code": rc,
        "wall_seconds": round(elapsed, 3),
        "downloaded_bytes": size,
        "downloaded_gib": round(size / 1024**3, 3),
        "minimum_bytes": minimum,
        "log_file": str(log_path),
    }
    print("MODEL_DOWNLOAD_FINISHED " + json.dumps(result), flush=True)
    if rc != 0 or size < minimum:
        raise RuntimeError(f"Model download incomplete: {result}")
    return result


def request_json(url: str, payload: dict | None = None, timeout: int = 3600) -> tuple[dict, float]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=data, headers=headers,
                                 method="GET" if payload is None else "POST")
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as response:
            body = response.read()
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail[:4000]}") from exc
    elapsed = time.perf_counter() - started
    return json.loads(body), elapsed


def wait_for_server(base_url: str, process: subprocess.Popen, log_path: pathlib.Path,
                    timeout: int) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"llama-server exited early with code {process.returncode}; "
                f"see {log_path}"
            )
        try:
            request_json(base_url + "/health", timeout=5)
            print("MF_LLAMASERVER_HEALTH=READY", flush=True)
            return
        except Exception:
            time.sleep(5)
    raise TimeoutError(f"llama-server did not become healthy within {timeout}s")


def completion(base_url: str, messages: list[dict], tools: list[dict],
               max_tokens: int, timeout: int) -> tuple[dict, float]:
    payload = {
        "model": "matrixflow-qwen3-moe",
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "parallel_tool_calls": False,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    return request_json(base_url + "/v1/chat/completions", payload, timeout)


def usage_metrics(response: dict, elapsed: float) -> dict:
    usage = response.get("usage") or {}
    prompt = int(usage.get("prompt_tokens") or 0)
    generated = int(usage.get("completion_tokens") or 0)
    timings = response.get("timings") or {}
    return {
        "wall_seconds": round(elapsed, 4),
        "prompt_tokens": prompt,
        "completion_tokens": generated,
        "prompt_tokens_per_second": (
            float(timings["prompt_per_second"])
            if timings.get("prompt_per_second") is not None
            else round(prompt / elapsed, 3) if elapsed and prompt else None
        ),
        "decode_tokens_per_second": (
            float(timings["predicted_per_second"])
            if timings.get("predicted_per_second") is not None
            else round(generated / elapsed, 3) if elapsed and generated else None
        ),
        "server_timings": timings,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--llama-server", required=True)
    parser.add_argument("--model-dir", default="model-cache")
    parser.add_argument("--output-dir", default="moe-toolcall-results")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--predict", type=int, default=128)
    parser.add_argument("--context", type=int, default=2048)
    parser.add_argument("--timeout", type=int, default=2400)
    parser.add_argument("--model-repo", default=DEFAULT_REPO)
    parser.add_argument("--model-revision", default="main")
    parser.add_argument("--model-file", default=DEFAULT_FILE)
    parser.add_argument("--min-model-bytes", type=int, default=DEFAULT_MIN_BYTES)
    parser.add_argument("--rpc", required=True)
    args = parser.parse_args()

    output = pathlib.Path(args.output_dir)
    model_dir = pathlib.Path(args.model_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / args.model_file
    model_url = (
        f"https://huggingface.co/{args.model_repo}/resolve/"
        f"{args.model_revision}/{args.model_file}?download=true"
    )
    status = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "status": "FAIL",
        "model": {
            "repo": args.model_repo,
            "revision": args.model_revision,
            "file": args.model_file,
            "url": model_url,
            "expected_minimum_bytes": args.min_model_bytes,
        },
        "architecture": "Qwen3-30B-A3B-Instruct-2507 MoE",
        "quantization": "Q4_K_M",
        "context_tokens": args.context,
        "rpc_endpoints": args.rpc.split(","),
        "worker_count": 4,
        "worker_threads_each": args.threads,
        "aggregate_worker_threads": args.threads * 4,
        "tool_call_test": {"tool": "multiply", "arguments": {"a": 17, "b": 19},
                           "expected_result": 323},
    }
    server = None
    server_log_stream = None
    try:
        if not pathlib.Path(args.llama_server).is_file():
            raise FileNotFoundError(args.llama_server)

        if not model_path.is_file() or model_path.stat().st_size < args.min_model_bytes:
            status["download"] = download_model(
                model_url, model_path, args.min_model_bytes,
                output / "model-download.log", args.timeout,
            )
        if model_path.stat().st_size < args.min_model_bytes:
            raise RuntimeError(
                f"Downloaded model too small: {model_path.stat().st_size} bytes"
            )

        status["model"]["bytes"] = model_path.stat().st_size
        status["model"]["gib"] = round(model_path.stat().st_size / 1024**3, 3)
        status["model"]["sha256"] = sha256_file(model_path)

        import os
        env = dict(os.environ)
        env["OMP_NUM_THREADS"] = "1"
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["MKL_NUM_THREADS"] = "1"
        env["GGML_RPC_DEBUG"] = "2"

        command = [
            args.llama_server,
            "--model", str(model_path),
            "--ctx-size", str(args.context),
            "--threads", "1",
            "--n-gpu-layers", "99",
            "--rpc", args.rpc,
            "--tensor-split", "1,1,1,1",
            "--host", "127.0.0.1",
            "--port", "8080",
            "--jinja",
        ]
        status["server_command"] = command
        server_log = output / "llama-server.log"
        server_log_stream = server_log.open("w")
        print("MF_MOE_SERVER_STARTING=1", flush=True)
        server = subprocess.Popen(command, env=env, stdout=server_log_stream,
                                  stderr=subprocess.STDOUT)
        wait_for_server("http://127.0.0.1:8080", server, server_log, args.timeout)
        status["server_started"] = True

        tools = [{
            "type": "function",
            "function": {
                "name": "multiply",
                "description": "Multiply two integers and return the exact product.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "integer", "description": "First integer"},
                        "b": {"type": "integer", "description": "Second integer"},
                    },
                    "required": ["a", "b"],
                    "additionalProperties": False,
                },
            },
        }]
        messages = [
            {"role": "system", "content":
             "You are a tool-using assistant. For arithmetic, you MUST call the "
             "provided function rather than calculating in your own text."},
            {"role": "user", "content":
             "Use the multiply tool to calculate 17 times 19. Call the tool now."},
        ]
        first, first_elapsed = completion(
            "http://127.0.0.1:8080", messages, tools, args.predict, args.timeout
        )
        first_choice = (first.get("choices") or [{}])[0]
        first_message = first_choice.get("message") or {}
        calls = first_message.get("tool_calls") or []
        first_metrics = usage_metrics(first, first_elapsed)
        if first_metrics["completion_tokens"] <= 0:
            raise RuntimeError("The server did not return completion-token usage for the tool-call turn.")
        status["tool_call_generation"] = {
            "metrics": first_metrics,
            "finish_reason": first_choice.get("finish_reason"),
            "assistant_message": first_message,
            "tool_calls": calls,
        }
        if not calls:
            raise RuntimeError(
                "Model did not emit a structured tool_calls response. "
                "Inspect llama-server.log and tool_call_generation."
            )

        call = calls[0]
        function = call.get("function") or {}
        if function.get("name") != "multiply":
            raise RuntimeError(f"Unexpected tool selected: {function.get('name')}")
        raw_args = function.get("arguments", "{}")
        parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        a, b = int(parsed_args["a"]), int(parsed_args["b"])
        if (a, b) != (17, 19):
            raise RuntimeError(f"Tool arguments mismatch: {(a, b)}")
        tool_result = a * b
        status["tool_execution"] = {
            "tool_name": "multiply",
            "arguments": {"a": a, "b": b},
            "result": tool_result,
            "execution": "local allowlisted Python function",
        }
        messages.append(first_message)
        messages.append({
            "role": "tool",
            "tool_call_id": call.get("id", "matrixflow-multiply-1"),
            "name": "multiply",
            "content": str(tool_result),
        })
        second, second_elapsed = completion(
            "http://127.0.0.1:8080", messages, tools, args.predict, args.timeout
        )
        second_choice = (second.get("choices") or [{}])[0]
        final_message = second_choice.get("message") or {}
        final_text = final_message.get("content") or ""
        second_metrics = usage_metrics(second, second_elapsed)
        if second_metrics["completion_tokens"] <= 0:
            raise RuntimeError("The server did not return completion-token usage for the tool-result turn.")
        status["tool_result_followup"] = {
            "metrics": second_metrics,
            "finish_reason": second_choice.get("finish_reason"),
            "assistant_text": final_text,
        }
        if "323" not in final_text:
            raise RuntimeError(
                "Model did not correctly incorporate the tool result 323."
            )

        total_seconds = first_elapsed + second_elapsed
        total_generated = (
            first_metrics["completion_tokens"] + second_metrics["completion_tokens"]
        )
        status["token_speed"] = {
            "total_model_generation_seconds": round(total_seconds, 4),
            "total_completion_tokens": total_generated,
            "combined_effective_completion_tokens_per_second": (
                round(total_generated / total_seconds, 3) if total_seconds else None
            ),
            "first_tool_call_decode_tokens_per_second":
                usage_metrics(first, first_elapsed)["decode_tokens_per_second"],
            "followup_decode_tokens_per_second":
                usage_metrics(second, second_elapsed)["decode_tokens_per_second"],
        }
        status["status"] = "PASS"
        status["interpretation"] = (
            "The Qwen3 MoE model completed a two-turn OpenAI-compatible tool-call "
            "round trip over four llama.cpp RPC devices. Each worker must separately "
            "pass the GRAPH_COMPUTE log proof before the run is accepted."
        )
    except Exception as exc:
        status["status"] = "FAIL"
        status["error"] = str(exc)
        status["traceback"] = traceback.format_exc()
    finally:
        if server is not None and server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
        if server_log_stream is not None:
            server_log_stream.close()

    (output / "status.json").write_text(json.dumps(status, indent=2) + "\n")
    print(json.dumps(status, indent=2), flush=True)
    if status["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
