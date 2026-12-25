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

PROMPT_GROUPS = (
    (
        "cpu-microarchitecture",
        (
            "Trace an integer addition through instruction fetch, decode, register read, ALU execution, and architectural writeback.",
            "Explain how a five-stage processor pipeline handles data hazards and how forwarding differs from stalling.",
            "Compare branch prediction, speculative execution, and precise retirement in a modern CPU.",
            "Describe how an L1 data cache, L2 cache, and last-level cache cooperate when a program revisits the same memory region.",
            "Explain how interrupts and exceptions preserve a precise architectural state while instructions are in flight.",
        ),
    ),
    (
        "digital-logic",
        (
            "Derive the sum and carry equations for a one-bit full adder and explain how carry propagates across a word.",
            "Compare ripple-carry, carry-lookahead, and prefix adders in area, logic depth, and wiring cost.",
            "Explain how a finite-state machine represents state transitions and why reset behavior must be defined.",
            "Describe the difference between combinational logic and sequential logic using a register file as an example.",
            "Explain how synchronous logic uses a clock edge and setup and hold constraints to preserve state.",
        ),
    ),
    (
        "linear-algebra",
        (
            "Explain how matrix multiplication maps a row of one matrix against columns of another and where accumulation occurs.",
            "Describe singular value decomposition and how the singular spectrum indicates numerical rank.",
            "Compare QR factorization and LU factorization as tools for solving linear systems.",
            "Explain tensor contraction using explicit index notation and identify which axes are reduced.",
            "Describe how conditioning affects the accuracy of a least-squares solution when input samples are nearly dependent.",
        ),
    ),
    (
        "neural-networks",
        (
            "Explain how an attention layer forms queries, keys, and values and combines information across token positions.",
            "Describe the role of normalization and residual connections in stabilizing a deep transformer.",
            "Explain how a gated MLP computes gate and up projections, applies a nonlinearity, multiplies elementwise, and uses a down projection.",
            "Compare training-time and inference-time computation in a feed-forward neural network.",
            "Explain how a low-rank approximation to one linear layer can alter downstream nonlinear activations in a multi-layer model.",
        ),
    ),
    (
        "quantization-and-approximation",
        (
            "Compare FP32, FP16, BF16, INT8, and signed INT4 representations in precision, dynamic range, and storage.",
            "Explain symmetric and asymmetric quantization and how a scale and zero point affect reconstruction.",
            "Describe why sparse residual corrections can recover large weight errors but require coordinate metadata.",
            "Compare blockwise quantization with one global scale when different tensor regions have different value ranges.",
            "Explain why a storage compression ratio does not by itself establish accuracy or inference speed improvement.",
        ),
    ),
    (
        "memory-and-parallel-computing",
        (
            "Explain cache-line utilization and why contiguous memory access often outperforms pointer chasing.",
            "Compare static work partitioning with a dynamic work queue when task sizes vary.",
            "Describe false sharing and how independent threads can contend for the same cache line.",
            "Explain the tradeoff between recomputing a value and loading it from a memory hierarchy.",
            "Describe backpressure in a streaming pipeline and how bounded queues prevent unbounded memory growth.",
        ),
    ),
    (
        "accelerators-and-fabric",
        (
            "Compare a GPU SIMT execution model with a systolic array that moves operands through a regular processing-element grid.",
            "Explain how an FPGA lookup table and routing fabric can implement a small arithmetic datapath.",
            "Describe how a multidimensional lattice can assign local operators to cells while retaining connections between cells.",
            "Compare a shared global basis with independent per-tile bases for a matrix whose output channels have different structure.",
            "Explain how data movement and interconnect topology can dominate arithmetic cost in a large accelerator.",
        ),
    ),
    (
        "measurement-and-validation",
        (
            "Design a benchmark that separates one-time factor construction from repeated matrix application and reports both costs.",
            "Explain why a deterministic dense reference implementation is valuable when validating an optimized numerical kernel.",
            "Describe how to choose calibration and holdout datasets so that an approximation is not evaluated on the data used to fit it.",
            "Compare median timing, minimum timing, and percentile timing when measuring a short CPU kernel.",
            "Explain how to distinguish a genuine algorithmic speedup from a result caused by warm caches or a different batch size.",
        ),
    ),
)

PROMPTS = tuple(
    prompt
    for _group_name, group_prompts in PROMPT_GROUPS
    for prompt in group_prompts
)
TRAIN_PROMPT_INDICES = tuple(
    group_index * 5 + prompt_offset
    for group_index in range(len(PROMPT_GROUPS))
    for prompt_offset in range(4)
)
HOLDOUT_PROMPT_INDICES = tuple(
    group_index * 5 + 4 for group_index in range(len(PROMPT_GROUPS))
)
PROMPT_SPLIT_METHOD = (
    "balanced topic-group split; four training prompts and one holdout prompt per five-prompt domain group"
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
    train_prompt_indices = TRAIN_PROMPT_INDICES
    holdout_prompt_indices = HOLDOUT_PROMPT_INDICES
    train_prompt_index_set = set(train_prompt_indices)
    if len(PROMPT_GROUPS) != 8 or any(len(group) != 5 for _, group in PROMPT_GROUPS):
        raise ValueError("Pass49 requires eight balanced groups of five prompts")
    if len(PROMPTS) != 40 or len(train_prompt_indices) != 32 or len(holdout_prompt_indices) != 8:
        raise ValueError("Pass49 requires exactly 40 prompts split 32/8")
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
                    "train" if prompt_index in train_prompt_index_set else "holdout"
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
        "experiment": "pass49_smollm2_layer15_balanced_activation_capture",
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
            "method": PROMPT_SPLIT_METHOD,
            "train_prompt_indices": list(train_prompt_indices),
            "holdout_prompt_indices": list(holdout_prompt_indices),
            "train_prompt_count": len(train_prompt_indices),
            "holdout_prompt_count": len(holdout_prompt_indices),
            "group_count": len(PROMPT_GROUPS),
            "prompts_per_group": 5,
            "holdout_offset_within_each_group": 4,
            "groups": [
                {
                    "name": name,
                    "prompt_indices": list(range(group_index * 5, group_index * 5 + 5)),
                    "train_prompt_indices": list(range(group_index * 5, group_index * 5 + 4)),
                    "holdout_prompt_index": group_index * 5 + 4,
                }
                for group_index, (name, _prompts) in enumerate(PROMPT_GROUPS)
            ],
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
