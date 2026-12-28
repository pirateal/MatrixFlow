#!/usr/bin/env python3
"""Compare Q4_K_M dense and MoE autoregressive CPU generation with llama.cpp."""
from __future__ import annotations
import argparse, json, os, platform, shutil, socket, subprocess, tempfile, time, urllib.error, urllib.request
from pathlib import Path
from typing import Any

PROMPT = "Explain how CPU cache locality affects transformer inference performance. Give a concise engineering answer with practical examples."
MODELS = [
    {
        "key": "qwen3_06b_q4km",
        "repo_id": "NANI-Nithin/Qwen3-0.6B-GGUF",
        "filename": "Qwen3-0.6B-Q4_K_M.gguf",
        "architecture": "dense",
        "total_parameters": "0.6B",
        "active_parameters": "0.6B",
        "chat_prefix": "<|im_start|>user\n",
        "chat_suffix": "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
    },
    {
        "key": "qwen3_17b_q4km",
        "repo_id": "bartowski/Qwen_Qwen3-1.7B-GGUF",
        "filename": "Qwen_Qwen3-1.7B-Q4_K_M.gguf",
        "architecture": "dense",
        "total_parameters": "1.7B",
        "active_parameters": "1.7B",
        "chat_prefix": "<|im_start|>user\n",
        "chat_suffix": "<|im_end|>\n<|im_start|>assistant\n<think>\n</think>\n",
    },
    {
        "key": "llama32_1b_q4km",
        "repo_id": "bartowski/Llama-3.2-1B-Instruct-GGUF",
        "filename": "Llama-3.2-1B-Instruct-Q4_K_M.gguf",
        "architecture": "dense",
        "total_parameters": "1.0B",
        "active_parameters": "1.0B",
        "chat_prefix": "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n",
        "chat_suffix": "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
    },
    {
        "key": "gemma3_1b_q4km",
        "repo_id": "bartowski/google_gemma-3-1b-it-GGUF",
        "filename": "google_gemma-3-1b-it-Q4_K_M.gguf",
        "architecture": "dense",
        "total_parameters": "1.0B",
        "active_parameters": "1.0B",
        "chat_prefix": "<start_of_turn>user\n",
        "chat_suffix": "<end_of_turn>\n<start_of_turn>model\n",
    },
    {
        "key": "phi4_mini_q4km",
        "repo_id": "bartowski/microsoft_Phi-4-mini-instruct-GGUF",
        "filename": "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf",
        "architecture": "dense",
        "total_parameters": "3.8B",
        "active_parameters": "3.8B",
        "chat_prefix": "<|user|>",
        "chat_suffix": "<|end|><|assistant|>",
    },
    {
        "key": "qwen15_moe_a27b_q4km",
        "repo_id": "cApMaN1987/Qwen1.5-MoE-A2.7B-Q4_K_M-GGUF",
        "filename": "qwen1.5-moe-a2.7b-q4_k_m.gguf",
        "architecture": "mixture_of_experts",
        "total_parameters": "14.3B",
        "active_parameters": "2.7B",
        "chat_prefix": "<|im_start|>user\n",
        "chat_suffix": "<|im_end|>\n<|im_start|>assistant\n",
    },
]

def request_json(url: str, payload: dict[str, Any] | None = None, timeout: int = 180) -> dict[str, Any]:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read())

def wait_server(base: str, proc: subprocess.Popen, timeout: int = 900) -> float:
    started = time.perf_counter()
    while time.perf_counter() - started < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
        try:
            request_json(base + "/health", timeout=3)
            return time.perf_counter() - started
        except Exception:
            time.sleep(2)
    raise TimeoutError("llama-server health check timed out")

def run_one(model: dict[str, str], model_path: Path, server_bin: str, threads: int,
            generated_tokens: int, repeats: int, port: int) -> dict[str, Any]:
    base = f"http://127.0.0.1:{port}"
    log_path = Path(f"{model['key']}-llama-server.log")
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [server_bin, "-m", str(model_path), "-c", "512", "-t", str(threads),
             "-ngl", "0", "--host", "127.0.0.1", "--port", str(port),
             "--no-webui", "-np", "1"],
            stdout=log, stderr=subprocess.STDOUT,
        )
        try:
            server_start_seconds = wait_server(base, proc)
            prompt = model["chat_prefix"] + PROMPT + model["chat_suffix"]
            payload = {
                "prompt": prompt, "n_predict": generated_tokens, "temperature": 0.0,
                "seed": 20261228, "stream": False, "cache_prompt": False,
                "ignore_eos": True, "top_k": 1,
            }
            warmup = request_json(base + "/completion", payload)
            if "timings" not in warmup:
                raise RuntimeError(f"llama-server response missing timings: {warmup}")
            runs = []
            for index in range(repeats):
                result = request_json(base + "/completion", payload)
                timings = result["timings"]
                prompt_n = int(timings["prompt_n"])
                predicted_n = int(timings["predicted_n"])
                prompt_ms = float(timings["prompt_ms"])
                predicted_ms = float(timings["predicted_ms"])
                if prompt_n <= 0 or predicted_n <= 0 or prompt_ms <= 0 or predicted_ms <= 0:
                    raise RuntimeError(f"invalid llama.cpp timing result: {timings}")
                runs.append({
                    "repeat": index + 1,
                    "prompt_tokens": prompt_n,
                    "generated_tokens": predicted_n,
                    "prefill_tokens_per_second": prompt_n * 1000.0 / prompt_ms,
                    "decode_tokens_per_second": predicted_n * 1000.0 / predicted_ms,
                    "decode_ms_per_token": predicted_ms / predicted_n,
                    "prompt_eval_ms": prompt_ms,
                    "decode_ms": predicted_ms,
                    "server_reported_timings": timings,
                    "output_preview": str(result.get("content", ""))[:500],
                })
            def median(key: str) -> float:
                vals = sorted(float(row[key]) for row in runs)
                n = len(vals)
                return vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2
            return {
                "model": model,
                "model_file_bytes": model_path.stat().st_size,
                "server_start_seconds": server_start_seconds,
                "warmup_generated_tokens": int(warmup["timings"]["predicted_n"]),
                "runs": runs,
                "median_prompt_tokens": median("prompt_tokens"),
                "median_generated_tokens": median("generated_tokens"),
                "median_prefill_tokens_per_second": median("prefill_tokens_per_second"),
                "median_decode_tokens_per_second": median("decode_tokens_per_second"),
                "median_decode_ms_per_token": median("decode_ms_per_token"),
            }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", default="./llama.cpp/build/bin/llama-server")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--generated-tokens", type=int, default=24)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, default=Path("q4-dense-moe-cpu-report.json"))
    args = parser.parse_args()
    if not Path(args.server).exists():
        raise FileNotFoundError(args.server)
    from huggingface_hub import HfApi, hf_hub_download
    api = HfApi()
    reports = []
    for index, model in enumerate(MODELS):
        info = api.model_info(model["repo_id"], revision="main")
        revision = info.sha
        if not revision:
            raise RuntimeError(f"could not resolve immutable revision for {model['repo_id']}")
        # Keep only one checkpoint on the runner disk at a time. Some MoE
        # checkpoints are large; an isolated cache avoids accumulating blobs.
        with tempfile.TemporaryDirectory(prefix=f"mf-{model['key']}-") as cache:
            path = Path(hf_hub_download(
                repo_id=model["repo_id"], filename=model["filename"],
                revision=revision, cache_dir=cache
            ))
            report = run_one(model, path, args.server, args.threads,
                             args.generated_tokens, args.repeats, 8080 + index)
            report["model"]["resolved_revision"] = revision
            report["model"]["model_path_name"] = path.name
            reports.append(report)
    result = {
        "status": "completed",
        "benchmark": "llama_cpp_q4_multimodel_cpu_autoregressive",
        "runtime": {
            "platform": platform.platform(), "logical_cpu_count": os.cpu_count(),
            "threads": args.threads, "backend": "llama.cpp CPU, no GPU layers",
            "llama_server": args.server,
        },
        "prompt_text": PROMPT,
        "requested_generated_tokens": args.generated_tokens,
        "repeats": args.repeats,
        "models": reports,
        "scope": {
            "full_model_autoregressive_generation": True,
            "kv_cache_reused_within_generation": True,
            "q4_quantization": "Q4_K_M",
            "matrixflow_custom_kernels_used": False,
            "comparison_note": (
                 "All models use llama.cpp and Q4_K_M, identical user prompt, "
                "thread count and requested output length. Compare decode tok/s "
                "within this benchmark. The earlier Transformers FP32 result uses "
                "a different runtime and should be treated as a separate baseline."
            ),
        },
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
