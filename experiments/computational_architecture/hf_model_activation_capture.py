"""Capture actual layer-15 MLP projection inputs from a pinned SmolLM2 forward pass.

The model is loaded on CPU in FP32 from an immutable Hugging Face revision.
Forward-pre-hooks capture the inputs to gate_proj, up_proj and down_proj.
The captured inputs are used only for output-error evaluation and benchmark
inputs; no model weights are modified or fine-tuned.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import transformers
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = (
    "Explain how a classical computer executes an integer addition, from instruction decode through the arithmetic logic unit and register writeback.",
    "A neural network can be represented as a sequence of matrix operations, nonlinear functions, residual paths, and normalization stages. Describe how these pieces cooperate.",
    "In a small embedded system, memory bandwidth and cache locality can matter as much as the number of arithmetic operations. Give a practical example.",
    "Write a short technical explanation of how a RISC-V processor handles a load instruction and why address generation must be exact.",
    "Consider a four-dimensional tensor whose outer cells share local bases but retain independent interaction cores. Explain what information is shared and what remains local.",
    "A compiler transforms a program into a sequence of machine instructions. Compare instruction scheduling, register allocation, and cache-aware data layout.",
    "Describe the differences between lossless data representation, lossy approximation, quantization error, and numerical round-off.",
    "An accelerator contains many small processing elements connected by a regular fabric. Explain why communication topology and work distribution affect performance.",
    "Explain how a feed-forward language-model layer uses gate and up projections, a nonlinear activation, elementwise multiplication, and a down projection.",
    "A deterministic reference implementation is used to validate an optimized kernel. Explain why the reference should remain simple and independent of the optimized code.",
    "Describe a reliable experiment for comparing dense matrix multiplication with a structured low-rank or tensor-factorized implementation.",
    "Explain why a large compression ratio does not automatically imply that an approximate neural-network representation preserves useful model behavior.",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture_activations(
    sample_dir: Path,
    output_dir: Path,
    *,
    max_tokens_per_prompt: int = 96,
    threads: int = 4,
) -> dict:
    sample_manifest = json.loads(
        (sample_dir / "manifest.json").read_text(encoding="utf-8")
    )
    model_id = sample_manifest["model_id"]
    revision = sample_manifest["model_revision"]
    model_sha256 = sample_manifest["model_file_sha256"]
    layer_index = int(sample_manifest["layer_index"])
    if layer_index != 15:
        raise ValueError("this experiment is defined for layer 15")

    torch.set_num_threads(max(1, threads))
    tokenizer = AutoTokenizer.from_pretrained(
        model_id, revision=revision, use_fast=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        use_safetensors=True,
    )
    model.to("cpu")
    model.eval()

    mlp = model.get_submodule(f"model.layers.{layer_index}.mlp")
    captured: dict[str, list[np.ndarray]] = defaultdict(list)
    captured_splits: dict[str, dict[str, list[np.ndarray]]] = {
        "train": defaultdict(list),
        "holdout": defaultdict(list),
    }
    active_prompt_split = {"name": "train"}
    train_prompt_count = max(1, (2 * len(PROMPTS)) // 3)
    handles = []

    def make_hook(name: str):
        def hook(_module, inputs):
            if not inputs or not isinstance(inputs[0], torch.Tensor):
                raise TypeError(f"{name} hook did not receive a tensor input")
            value = inputs[0].detach().to(device="cpu", dtype=torch.float32)
            value = value.reshape(-1, value.shape[-1]).contiguous().numpy()
            if value.shape[0]:
                chunk = value.copy()
                captured[name].append(chunk)
                captured_splits[active_prompt_split["name"]][name].append(chunk)
        return hook

    for projection in ("gate_proj", "up_proj", "down_proj"):
        module = getattr(mlp, projection, None)
        if module is None:
            raise AttributeError(f"SmolLM2 layer {layer_index} has no {projection} module")
        handles.append(module.register_forward_pre_hook(make_hook(projection)))

    token_counts: list[int] = []
    start = time.perf_counter()
    try:
        with torch.inference_mode():
            for prompt_index, prompt in enumerate(PROMPTS):
                active_prompt_split["name"] = (
                    "train" if prompt_index < train_prompt_count else "holdout"
                )
                encoded = tokenizer(
                    prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=max_tokens_per_prompt,
                    add_special_tokens=True,
                )
                token_counts.append(int(encoded["input_ids"].shape[-1]))
                model(**encoded, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()

    capture_ms = (time.perf_counter() - start) * 1000.0
    arrays: dict[str, np.ndarray] = {}
    projection_metadata: dict[str, dict] = {}
    split_metadata: dict[str, dict] = {}
    for projection in ("gate_proj", "up_proj", "down_proj"):
        chunks = captured.get(projection, [])
        train_chunks = captured_splits["train"].get(projection, [])
        holdout_chunks = captured_splits["holdout"].get(projection, [])
        if not chunks or not train_chunks or not holdout_chunks:
            raise RuntimeError(f"missing full/train/holdout activations for {projection}")
        value = np.concatenate(chunks, axis=0).astype(np.float32, copy=False)
        train_value = np.concatenate(train_chunks, axis=0).astype(np.float32, copy=False)
        holdout_value = np.concatenate(holdout_chunks, axis=0).astype(np.float32, copy=False)
        if not np.isfinite(value).all() or not np.isfinite(train_value).all() or not np.isfinite(holdout_value).all():
            raise FloatingPointError(f"non-finite activations captured for {projection}")
        arrays[projection] = value
        arrays[f"{projection}_train"] = train_value
        arrays[f"{projection}_holdout"] = holdout_value
        projection_metadata[projection] = {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "rows": int(value.shape[0]),
            "features": int(value.shape[1]),
        }
        split_metadata[projection] = {
            "train_shape": list(train_value.shape),
            "holdout_shape": list(holdout_value.shape),
            "train_rows": int(train_value.shape[0]),
            "holdout_rows": int(holdout_value.shape[0]),
            "features": int(value.shape[1]),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    archive_path = output_dir / "activations.npz"
    np.savez_compressed(archive_path, **arrays)
    prompts_digest = hashlib.sha256("\n".join(PROMPTS).encode("utf-8")).hexdigest()
    manifest = {
        "experiment": "pass44_smollm2_layer15_forward_activations",
        "model_id": model_id,
        "model_revision": revision,
        "model_file_sha256": model_sha256,
        "layer_index": layer_index,
        "activation_source": "CPU FP32 full causal-language-model forward; layer-15 MLP forward-pre-hooks",
        "execution_device": "cpu",
        "model_weight_dtype": "float32 (source BF16 values loaded from the pinned checkpoint)",
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "python_version": platform.python_version(),
        "torch_threads": torch.get_num_threads(),
        "prompt_count": len(PROMPTS),
        "prompt_set_sha256": prompts_digest,
        "prompt_split": {
            "method": "fixed disjoint prompt split; first two-thirds train, final one-third holdout",
            "train_prompt_indices": list(range(train_prompt_count)),
            "holdout_prompt_indices": list(range(train_prompt_count, len(PROMPTS))),
            "train_prompt_count": train_prompt_count,
            "holdout_prompt_count": len(PROMPTS) - train_prompt_count,
            "projections": split_metadata,
        },
        "tokens_per_prompt": token_counts,
        "total_prompt_tokens": int(sum(token_counts)),
        "capture_ms": capture_ms,
        "projections": projection_metadata,
        "activation_file": archive_path.name,
        "activation_file_bytes": archive_path.stat().st_size,
        "activation_file_sha256": sha256_file(archive_path),
        "measurement_policy": (
            "Output error is evaluated across every captured token input. "
            "Apply timing uses the first 32 captured rows per projection."
        ),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", type=Path, default=Path("model-sample"))
    parser.add_argument("--output-dir", type=Path, default=Path("activation-data"))
    parser.add_argument("--max-tokens-per-prompt", type=int, default=96)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.max_tokens_per_prompt < 8 or args.threads < 1:
        raise ValueError("max tokens must be >=8 and thread count positive")
    manifest = capture_activations(
        args.sample_dir,
        args.output_dir,
        max_tokens_per_prompt=args.max_tokens_per_prompt,
        threads=args.threads,
    )
    print(json.dumps(manifest, sort_keys=True))


if __name__ == "__main__":
    main()
