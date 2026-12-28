#!/usr/bin/env python3
"""CPU autoregressive token-speed benchmark for a small, real Qwen3 checkpoint.

This is a full-model CPU baseline, separate from the 30B-A3B layer-0 reference.
It reports prefill throughput, autoregressive decode throughput, TTFT, end-to-end
generated-token throughput, model-load time and peak process RSS.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
try:
    import resource
except ImportError:  # Windows local runs
    resource = None
import statistics
import time
from pathlib import Path
from typing import Any

EXPECTED_REVISION_PREFIX = "c1899de"
MODEL_ID = "Qwen/Qwen3-0.6B"
PROMPT = (
    "Explain how CPU cache locality affects transformer inference performance. "
    "Give a concise engineering answer with practical examples."
)


def summarize_run(
    prompt_tokens: int,
    generated_tokens: int,
    decode_steps: int,
    prefill_seconds: float,
    decode_seconds: float,
) -> dict[str, float | int]:
    if prompt_tokens <= 0 or generated_tokens <= 0:
        raise ValueError("prompt and generated token counts must be positive")
    if prefill_seconds <= 0:
        raise ValueError("prefill_seconds must be positive")
    if decode_steps < 0 or decode_seconds < 0:
        raise ValueError("decode steps and time cannot be negative")
    if decode_steps == 0 and decode_seconds != 0:
        raise ValueError("nonzero decode time requires at least one decode step")
    return {
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "decode_forward_steps": decode_steps,
        "prefill_seconds": prefill_seconds,
        "decode_seconds": decode_seconds,
        "time_to_first_token_ms": prefill_seconds * 1000.0,
        "prefill_tokens_per_second": prompt_tokens / prefill_seconds,
        "decode_tokens_per_second": (
            decode_steps / decode_seconds if decode_steps and decode_seconds else 0.0
        ),
        "decode_ms_per_token": (
            decode_seconds * 1000.0 / decode_steps if decode_steps else 0.0
        ),
        "end_to_end_generated_tokens_per_second": (
            generated_tokens / (prefill_seconds + decode_seconds)
        ),
    }


def _peak_rss_mib() -> float | None:
    if resource is None:
        return None
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # Linux reports KiB; macOS reports bytes. GitHub Actions is Linux.
    return float(value / 1024.0 if platform.system() == "Linux" else value / (1024.0**2))


def run_benchmark(
    *,
    model_id: str = MODEL_ID,
    revision_prefix: str = EXPECTED_REVISION_PREFIX,
    generated_tokens: int = 32,
    repeats: int = 2,
    threads: int = 4,
) -> dict[str, Any]:
    import torch
    from huggingface_hub import HfApi, snapshot_download
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if generated_tokens < 2:
        raise ValueError("generated_tokens must be at least 2 to measure decode")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")

    available = os.cpu_count() or 1
    torch_threads = max(1, min(int(threads), available))
    torch.set_num_threads(torch_threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261228)

    api = HfApi()
    model_info = api.model_info(model_id, revision="main")
    resolved_revision = model_info.sha
    if not resolved_revision or not resolved_revision.startswith(revision_prefix):
        raise RuntimeError(
            f"checkpoint revision changed: expected prefix {revision_prefix}, "
            f"received {resolved_revision}"
        )

    download_started = time.perf_counter()
    snapshot_path = snapshot_download(
        repo_id=model_id,
        revision=resolved_revision,
        allow_patterns=[
            "*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken",
            "merges.txt", "vocab.json",
        ],
    )
    checkpoint_download_seconds = time.perf_counter() - download_started
    model_load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot_path, trust_remote_code=False, local_files_only=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        snapshot_path,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        trust_remote_code=False,
        local_files_only=True,
    )
    model.to("cpu")
    model.eval()
    model_load_seconds = time.perf_counter() - model_load_started

    messages = [{"role": "user", "content": PROMPT}]
    input_ids = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
        return_tensors="pt",
    )
    if not isinstance(input_ids, torch.Tensor):
        input_ids = torch.tensor(input_ids, dtype=torch.long)
    input_ids = input_ids.to("cpu")
    prompt_tokens = int(input_ids.shape[-1])
    if prompt_tokens < 2:
        raise RuntimeError("tokenized prompt unexpectedly short")

    # Untimed warm-up uses a bounded prefix and discards its KV cache.
    warmup_ids = input_ids[:, : min(prompt_tokens, 16)]
    with torch.inference_mode():
        _ = model(input_ids=warmup_ids, use_cache=True)
    del _

    run_reports: list[dict[str, Any]] = []
    for repeat_index in range(repeats):
        with torch.inference_mode():
            prefill_started = time.perf_counter()
            prefill_output = model(input_ids=input_ids, use_cache=True)
            next_token = torch.argmax(prefill_output.logits[:, -1, :], dim=-1, keepdim=True)
            past_key_values = prefill_output.past_key_values
            prefill_seconds = time.perf_counter() - prefill_started

            generated_ids = [int(next_token.item())]
            decode_steps = 0
            decode_started = time.perf_counter()
            for _step in range(generated_tokens - 1):
                decode_output = model(
                    input_ids=next_token,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                past_key_values = decode_output.past_key_values
                next_token = torch.argmax(
                    decode_output.logits[:, -1, :], dim=-1, keepdim=True
                )
                token_id = int(next_token.item())
                generated_ids.append(token_id)
                decode_steps += 1
                if tokenizer.eos_token_id is not None and token_id == tokenizer.eos_token_id:
                    break
            decode_seconds = time.perf_counter() - decode_started

        metrics = summarize_run(
            prompt_tokens=prompt_tokens,
            generated_tokens=len(generated_ids),
            decode_steps=decode_steps,
            prefill_seconds=prefill_seconds,
            decode_seconds=decode_seconds,
        )
        metrics["repeat"] = repeat_index + 1
        metrics["generated_token_ids"] = generated_ids
        run_reports.append(metrics)
        del prefill_output, decode_output, past_key_values

    def median_metric(name: str) -> float:
        return float(statistics.median(float(row[name]) for row in run_reports))

    config = model.config
    snapshot_bytes = sum(
        path.stat().st_size for path in Path(snapshot_path).rglob("*") if path.is_file()
    )
    return {
        "status": "completed",
        "benchmark": "full_model_cpu_autoregressive_decode",
        "model_id": model_id,
        "model_revision": resolved_revision,
        "model_revision_prefix_expected": revision_prefix,
        "model_config": {
            "model_type": getattr(config, "model_type", None),
            "architectures": getattr(config, "architectures", None),
            "num_hidden_layers": getattr(config, "num_hidden_layers", None),
            "hidden_size": getattr(config, "hidden_size", None),
            "num_attention_heads": getattr(config, "num_attention_heads", None),
            "num_key_value_heads": getattr(config, "num_key_value_heads", None),
            "vocab_size": getattr(config, "vocab_size", None),
        },
        "runtime": {
            "device": "cpu",
            "torch_version": torch.__version__,
            "transformers_version": __import__("transformers").__version__,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "logical_cpu_count": available,
            "torch_threads": torch_threads,
            "dtype": "float32",
            "peak_process_rss_mib": _peak_rss_mib(),
            "model_snapshot_bytes": snapshot_bytes,
            "checkpoint_download_seconds": checkpoint_download_seconds,
            "model_load_seconds": model_load_seconds,
        },
        "prompt": {
            "text": PROMPT,
            "token_count": prompt_tokens,
            "input_ids": input_ids[0].tolist(),
            "chat_template_thinking": False,
        },
        "measurement": {
            "warmup_passes": 1,
            "repeats": repeats,
            "requested_generated_tokens": generated_tokens,
            "runs": run_reports,
            "median_prefill_tokens_per_second": median_metric("prefill_tokens_per_second"),
            "median_decode_tokens_per_second": median_metric("decode_tokens_per_second"),
            "median_decode_ms_per_token": median_metric("decode_ms_per_token"),
            "median_end_to_end_generated_tokens_per_second": median_metric(
                "end_to_end_generated_tokens_per_second"
            ),
            "median_time_to_first_token_ms": median_metric("time_to_first_token_ms"),
        },
        "scope": {
            "full_model_forward": True,
            "autoregressive_token_feedback": True,
            "past_key_values_reused": True,
            "cpu_only": True,
            "matrixflow_custom_kernels_used": False,
            "large_moe_checkpoint_used": False,
            "note": (
                "This is a real full-model CPU baseline using the dense Qwen3-0.6B "
                "checkpoint. It is not a speed claim for the 30B-A3B MoE model or "
                "for MatrixFlow kernels. The 30B-A3B layer-0 tests remain separate."
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated-tokens", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("qwen3-cpu-token-speed.json"))
    args = parser.parse_args()
    report = run_benchmark(
        generated_tokens=args.generated_tokens,
        repeats=args.repeats,
        threads=args.threads,
    )
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
