#!/usr/bin/env python3
"""Fetch three real tensors for one Qwen3 expert and execute its CPU MLP path.

The model checkpoint is not downloaded. Each weight is fetched via a strict
HTTP byte range derived from its Safetensors header and index entry.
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

from checkpoint_metadata import (
    DEFAULT_REPO_ID,
    DEFAULT_REVISION,
    CheckpointMetadataError,
    _config_dimensions,
    fetch_json,
    fetch_safetensors_header_info,
    fetch_safetensors_tensor_payload,
)


def decode_safetensors_array(payload: bytes, dtype: str, shape: list[int]):
    """Decode a small Safetensors tensor into an FP32 NumPy array."""
    try:
        import numpy as np
    except ImportError as exc:
        raise CheckpointMetadataError(
            "NumPy is required for the bounded expert CPU execution test"
        ) from exc

    expected_elements = math.prod(shape)
    if dtype == "BF16":
        raw = np.frombuffer(payload, dtype="<u2")
        if raw.size != expected_elements:
            raise CheckpointMetadataError("BF16 payload element count mismatch")
        words = raw.astype(np.uint32) << 16
        return words.view(np.float32).reshape(shape)
    if dtype == "F16":
        raw = np.frombuffer(payload, dtype="<f2")
    elif dtype == "F32":
        raw = np.frombuffer(payload, dtype="<f4")
    else:
        raise CheckpointMetadataError(
            f"unsupported expert tensor dtype for CPU smoke test: {dtype}"
        )
    if raw.size != expected_elements:
        raise CheckpointMetadataError(f"{dtype} payload element count mismatch")
    return raw.astype(np.float32).reshape(shape)


def run_expert_smoke(
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = DEFAULT_REVISION,
    layer: int = 0,
    expert: int = 0,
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
    if not 0 <= expert < dims["experts"]:
        raise CheckpointMetadataError(f"expert must be in [0, {dims['experts'] - 1}]")
    if config.get("hidden_act", "silu") != "silu":
        raise CheckpointMetadataError(
            f"this reference path expects SiLU, got {config.get('hidden_act')!r}"
        )

    index = fetch_json(f"{base}/model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise CheckpointMetadataError("Safetensors index has no weight_map")
    hidden = dims["hidden_size"]
    intermediate = dims["expert_intermediate"]
    tensor_shapes = {
        "gate_proj": [intermediate, hidden],
        "up_proj": [intermediate, hidden],
        "down_proj": [hidden, intermediate],
    }
    tensor_names = {
        projection: (
            f"model.layers.{layer}.mlp.experts.{expert}.{projection}.weight"
        )
        for projection in tensor_shapes
    }

    selected_shards = {}
    for projection, name in tensor_names.items():
        shard = weight_map.get(name)
        if not isinstance(shard, str) or "/" in shard or not shard.endswith(".safetensors"):
            raise CheckpointMetadataError(f"checkpoint index is missing {name}")
        selected_shards[name] = shard

    header_cache: dict[str, tuple[int, dict[str, dict[str, Any]]]] = {}
    for shard in sorted(set(selected_shards.values())):
        header_cache[shard] = fetch_safetensors_header_info(f"{base}/{shard}")

    arrays = {}
    tensor_report = []
    total_payload_bytes = 0
    for projection, name in tensor_names.items():
        shard = selected_shards[name]
        header_length, shard_tensors = header_cache[shard]
        metadata = shard_tensors.get(name)
        if metadata is None:
            raise CheckpointMetadataError(
                f"tensor index points to {shard}, but its header lacks {name}"
            )
        expected_shape = tensor_shapes[projection]
        if metadata.get("shape") != expected_shape:
            raise CheckpointMetadataError(
                f"{name}: expected {expected_shape}, got {metadata.get('shape')}"
            )
        dtype = metadata.get("dtype", "unknown")
        if dtype not in {"BF16", "F16", "F32"}:
            raise CheckpointMetadataError(f"unsupported dtype for {name}: {dtype}")
        expected_bytes = math.prod(expected_shape) * {
            "BF16": 2, "F16": 2, "F32": 4
        }[dtype]
        payload = fetch_safetensors_tensor_payload(
            f"{base}/{shard}", header_length, metadata,
            max_bytes=16 * 1024 * 1024,
        )
        if len(payload) != expected_bytes:
            raise CheckpointMetadataError(
                f"{name}: expected {expected_bytes} bytes, got {len(payload)}"
            )
        arrays[projection] = decode_safetensors_array(
            payload, dtype, expected_shape
        )
        total_payload_bytes += len(payload)
        tensor_report.append({
            "name": name,
            "shard": shard,
            "dtype": dtype,
            "shape": expected_shape,
            "payload_bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        })

    import numpy as np

    # A deterministic low-amplitude test vector keeps the smoke run repeatable.
    x = np.linspace(-0.05, 0.05, hidden, dtype=np.float32)
    gate_linear = arrays["gate_proj"] @ x
    up_linear = arrays["up_proj"] @ x
    gate_silu = gate_linear / (1.0 + np.exp(-np.clip(gate_linear, -40.0, 40.0)))
    expert_hidden = gate_silu * up_linear
    output = arrays["down_proj"] @ expert_hidden

    finite = bool(np.isfinite(output).all())
    output_norm = float(np.linalg.norm(output))
    if not finite or not math.isfinite(output_norm) or output_norm <= 0.0:
        raise CheckpointMetadataError("expert CPU execution produced invalid output")

    return {
        "repo_id": repo_id,
        "revision": revision,
        "layer": layer,
        "expert": expert,
        "dtype": tensor_report[0]["dtype"],
        "tensors": tensor_report,
        "payload_bytes_downloaded": total_payload_bytes,
        "payload_mib_downloaded": round(total_payload_bytes / (1024**2), 3),
        "full_checkpoint_bytes_downloaded": False,
        "input_shape": [hidden],
        "expert_hidden_shape": [intermediate],
        "output_shape": list(output.shape),
        "output_norm_fp32": output_norm,
        "output_finite": finite,
        "operation": "gate_proj + up_proj -> SiLU(gate) * up -> down_proj",
        "execution": "NumPy CPU FP32 matmul after source-dtype conversion",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--expert", type=int, default=0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = run_expert_smoke(
            repo_id=args.repo_id, revision=args.revision,
            layer=args.layer, expert=args.expert,
        )
    except CheckpointMetadataError as exc:
        print(f"bounded expert smoke failed: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
