#!/usr/bin/env python3
"""Execute one real Qwen3 sparse-MoE layer with its real router and top-k experts.

Only the layer-0 router and the selected experts' three Safetensors tensors are
fetched using bounded byte ranges. This is one layer and one synthetic token,
not full-model inference.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

from checkpoint_expert_smoke import decode_safetensors_array
from checkpoint_metadata import (
    DEFAULT_REPO_ID,
    DEFAULT_REVISION,
    CheckpointMetadataError,
    _config_dimensions,
    fetch_json,
    fetch_safetensors_header_info,
    fetch_safetensors_tensor_payload,
)


def select_topk(
    router_logits: np.ndarray,
    top_k: int,
    *,
    norm_topk_prob: bool = True,
    routed_scaling_factor: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Softmax router, deterministic top-k selection and Qwen-style scaling."""
    logits = np.asarray(router_logits, dtype=np.float32).reshape(-1)
    if logits.size == 0 or not np.isfinite(logits).all():
        raise CheckpointMetadataError("router logits must be non-empty and finite")
    if not 1 <= top_k <= logits.size:
        raise CheckpointMetadataError("top_k outside router expert count")
    if not math.isfinite(routed_scaling_factor) or routed_scaling_factor <= 0:
        raise CheckpointMetadataError("routed_scaling_factor must be finite and positive")
    shifted = logits - float(np.max(logits))
    probabilities = np.exp(shifted)
    probabilities /= np.sum(probabilities, dtype=np.float64)
    # Stable ordering makes ties deterministic (lower expert index wins).
    selected = np.argsort(-logits, kind="stable")[:top_k]
    selected_weights = probabilities[selected].astype(np.float32)
    if norm_topk_prob:
        denominator = float(np.sum(selected_weights, dtype=np.float64))
        if denominator <= 0 or not math.isfinite(denominator):
            raise CheckpointMetadataError("selected router probabilities are invalid")
        selected_weights /= denominator
    selected_weights *= np.float32(routed_scaling_factor)
    return selected.astype(np.int64), selected_weights


def _get_tensor(
    *,
    base_url: str,
    name: str,
    weight_map: dict[str, str],
    header_cache: dict[str, tuple[int, dict[str, dict[str, Any]]]],
    expected_shape: list[int],
    max_bytes: int = 16 * 1024 * 1024,
) -> tuple[np.ndarray, dict[str, Any]]:
    shard = weight_map.get(name)
    if not isinstance(shard, str) or "/" in shard or not shard.endswith(".safetensors"):
        raise CheckpointMetadataError(f"checkpoint index is missing {name}")
    if shard not in header_cache:
        header_cache[shard] = fetch_safetensors_header_info(f"{base_url}/{shard}")
    header_length, shard_tensors = header_cache[shard]
    metadata = shard_tensors.get(name)
    if metadata is None:
        raise CheckpointMetadataError(
            f"weight index maps {name} to {shard}, but its header lacks that tensor"
        )
    if metadata.get("shape") != expected_shape:
        raise CheckpointMetadataError(
            f"{name}: expected shape {expected_shape}, got {metadata.get('shape')}"
        )
    dtype = metadata.get("dtype", "unknown")
    if dtype not in {"BF16", "F16", "F32"}:
        raise CheckpointMetadataError(f"unsupported dtype for {name}: {dtype}")
    payload = fetch_safetensors_tensor_payload(
        f"{base_url}/{shard}", header_length, metadata, max_bytes=max_bytes
    )
    element_bytes = {"BF16": 2, "F16": 2, "F32": 4}[dtype]
    expected_bytes = math.prod(expected_shape) * element_bytes
    if len(payload) != expected_bytes:
        raise CheckpointMetadataError(
            f"{name}: expected {expected_bytes} bytes, received {len(payload)}"
        )
    array = decode_safetensors_array(payload, dtype, expected_shape)
    record = {
        "name": name,
        "shard": shard,
        "dtype": dtype,
        "shape": expected_shape,
        "payload_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    return array, record


def run_sparse_layer_smoke(
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = DEFAULT_REVISION,
    layer: int = 0,
    seed: int = 20261228,
) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo_id):
        raise CheckpointMetadataError(f"invalid Hugging Face repo id: {repo_id!r}")
    if not re.fullmatch(r"[A-Fa-f0-9]{40}", revision):
        raise CheckpointMetadataError("revision must be a full 40-character commit SHA")

    base = f"https://huggingface.co/{repo_id}/resolve/{revision}"
    config = fetch_json(f"{base}/config.json")
    dims = _config_dimensions(config)
    if not 0 <= layer < dims["layers"]:
        raise CheckpointMetadataError(f"layer must be in [0, {dims['layers'] - 1}]")
    if config.get("hidden_act", "silu") != "silu":
        raise CheckpointMetadataError("the reference path currently supports SiLU experts")
    scoring = config.get("scoring_func", "softmax")
    if scoring != "softmax":
        raise CheckpointMetadataError(f"unsupported router scoring function: {scoring!r}")

    index = fetch_json(f"{base}/model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise CheckpointMetadataError("Safetensors index has no weight_map")

    hidden = dims["hidden_size"]
    experts = dims["experts"]
    intermediate = dims["expert_intermediate"]
    top_k = dims["top_k"]
    norm_topk_prob = bool(config.get("norm_topk_prob", True))
    routed_scaling_factor = float(config.get("routed_scaling_factor", 1.0))

    header_cache: dict[str, tuple[int, dict[str, dict[str, Any]]]] = {}
    router_name = f"model.layers.{layer}.mlp.gate.weight"
    router, router_record = _get_tensor(
        base_url=base, name=router_name, weight_map=weight_map,
        header_cache=header_cache, expected_shape=[experts, hidden],
    )

    rng = np.random.default_rng(seed)
    # A seeded, repeatable activation vector. This is not a model-produced hidden state.
    activation = rng.standard_normal(hidden, dtype=np.float32) * np.float32(0.025)
    router_logits = router @ activation
    selected_ids, selected_weights = select_topk(
        router_logits, top_k,
        norm_topk_prob=norm_topk_prob,
        routed_scaling_factor=routed_scaling_factor,
    )

    weighted_outputs = np.zeros(hidden, dtype=np.float32)
    expert_records = []
    outputs = []
    for expert_id, route_weight in zip(selected_ids.tolist(), selected_weights.tolist()):
        prefix = f"model.layers.{layer}.mlp.experts.{expert_id}"
        gate, gate_record = _get_tensor(
            base_url=base, name=f"{prefix}.gate_proj.weight",
            weight_map=weight_map, header_cache=header_cache,
            expected_shape=[intermediate, hidden],
        )
        up, up_record = _get_tensor(
            base_url=base, name=f"{prefix}.up_proj.weight",
            weight_map=weight_map, header_cache=header_cache,
            expected_shape=[intermediate, hidden],
        )
        down, down_record = _get_tensor(
            base_url=base, name=f"{prefix}.down_proj.weight",
            weight_map=weight_map, header_cache=header_cache,
            expected_shape=[hidden, intermediate],
        )
        gate_linear = gate @ activation
        up_linear = up @ activation
        gate_silu = gate_linear / (
            np.float32(1.0) + np.exp(-np.clip(gate_linear, -40.0, 40.0))
        )
        expert_hidden = gate_silu * up_linear
        expert_output = down @ expert_hidden
        weighted_outputs += np.float32(route_weight) * expert_output
        outputs.append(expert_output)
        expert_records.append({
            "expert_id": expert_id,
            "router_weight": route_weight,
            "tensor_records": [gate_record, up_record, down_record],
            "output_norm_fp32": float(np.linalg.norm(expert_output)),
        })

    total_payload_bytes = router_record["payload_bytes"] + sum(
        record["payload_bytes"]
        for expert in expert_records
        for record in expert["tensor_records"]
    )
    if len(set(selected_ids.tolist())) != top_k:
        raise CheckpointMetadataError("router selected duplicate expert IDs")
    if not np.isfinite(weighted_outputs).all():
        raise CheckpointMetadataError("weighted sparse layer output contains NaN or Inf")
    output_norm = float(np.linalg.norm(weighted_outputs))
    if not math.isfinite(output_norm) or output_norm <= 0:
        raise CheckpointMetadataError("weighted sparse layer output has invalid norm")

    return {
        "repo_id": repo_id,
        "revision": revision,
        "layer": layer,
        "seed": seed,
        "input_source": "seeded synthetic activation (not model-produced)",
        "router": {
            "tensor": router_record,
            "logits_shape": list(router_logits.shape),
            "top_k": top_k,
            "norm_topk_prob": norm_topk_prob,
            "routed_scaling_factor": routed_scaling_factor,
            "selected_expert_ids": selected_ids.tolist(),
            "selected_weights": selected_weights.tolist(),
            "selected_weight_sum": float(np.sum(selected_weights, dtype=np.float64)),
        },
        "experts": expert_records,
        "unique_shard_headers_fetched": sorted(header_cache),
        "tensor_payload_bytes_downloaded": total_payload_bytes,
        "tensor_payload_mib_downloaded": round(total_payload_bytes / (1024**2), 4),
        "full_checkpoint_bytes_downloaded": False,
        "input_shape": list(activation.shape),
        "output_shape": list(weighted_outputs.shape),
        "output_norm_fp32": output_norm,
        "output_finite": bool(np.isfinite(weighted_outputs).all()),
        "execution": "real Qwen3 layer router + top-k real BF16 expert weights; NumPy FP32 CPU",
        "scope": "one MoE layer, one synthetic token; not full transformer inference",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = run_sparse_layer_smoke(
            repo_id=args.repo_id, revision=args.revision,
            layer=args.layer, seed=args.seed,
        )
    except CheckpointMetadataError as exc:
        print(f"sparse layer smoke failed: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
