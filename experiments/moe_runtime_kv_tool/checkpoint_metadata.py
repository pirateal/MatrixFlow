#!/usr/bin/env python3
"""Inspect a pinned Hugging Face Safetensors checkpoint without downloading weights.

Only config.json, model.safetensors.index.json, and the leading Safetensors
headers are fetched. Weight payloads are never read or materialized.
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

DEFAULT_REPO_ID = "Qwen/Qwen3-30B-A3B-Instruct-2507"
DEFAULT_REVISION = "0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe"
USER_AGENT = "MatrixFlow-checkpoint-metadata/1.0"
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_HEADER_BYTES = 64 * 1024 * 1024


class CheckpointMetadataError(RuntimeError):
    """Raised when remote checkpoint metadata is incomplete or inconsistent."""


def _read_limited(response, limit: int) -> bytes:
    data = response.read(limit + 1)
    if len(data) > limit:
        raise CheckpointMetadataError(f"response exceeded safety limit ({limit} bytes)")
    return data


def fetch_bytes(url: str, *, headers: dict[str, str] | None = None,
                limit: int = MAX_JSON_BYTES) -> bytes:
    request_headers = {"User-Agent": USER_AGENT}
    request_headers.update(headers or {})
    request = urllib.request.Request(url, headers=request_headers)
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return _read_limited(response, limit)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise CheckpointMetadataError(f"failed to fetch {url}: {exc}") from exc


def fetch_json(url: str) -> dict[str, Any]:
    try:
        value = json.loads(fetch_bytes(url).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointMetadataError(f"invalid JSON from {url}: {exc}") from exc
    if not isinstance(value, dict):
        raise CheckpointMetadataError(f"expected JSON object from {url}")
    return value


def safetensors_header_from_bytes(data: bytes) -> dict[str, dict[str, Any]]:
    """Parse a complete Safetensors header buffer, useful for deterministic tests."""
    if len(data) < 8:
        raise CheckpointMetadataError("Safetensors header is shorter than 8-byte prefix")
    header_length = struct.unpack("<Q", data[:8])[0]
    if header_length <= 0 or header_length > MAX_HEADER_BYTES:
        raise CheckpointMetadataError(f"invalid Safetensors header length: {header_length}")
    if len(data) != 8 + header_length:
        raise CheckpointMetadataError(
            f"header buffer length mismatch: expected {8 + header_length}, got {len(data)}"
        )
    try:
        header = json.loads(data[8:].decode("utf-8").strip())
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CheckpointMetadataError(f"invalid Safetensors header JSON: {exc}") from exc
    if not isinstance(header, dict):
        raise CheckpointMetadataError("Safetensors header JSON must be an object")
    tensors: dict[str, dict[str, Any]] = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict) or not isinstance(entry.get("shape"), list):
            raise CheckpointMetadataError(f"invalid tensor entry for {name}")
        if not all(isinstance(dim, int) and dim >= 0 for dim in entry["shape"]):
            raise CheckpointMetadataError(f"invalid tensor dimensions for {name}")
        offsets = entry.get("data_offsets")
        metadata = {
            "shape": entry["shape"],
            "dtype": entry.get("dtype", "unknown"),
        }
        if offsets is not None:
            if (
                not isinstance(offsets, list) or len(offsets) != 2
                or not all(isinstance(value, int) and value >= 0 for value in offsets)
                or offsets[1] < offsets[0]
            ):
                raise CheckpointMetadataError(f"invalid data offsets for {name}")
            metadata["data_offsets"] = offsets
        tensors[name] = metadata
    return tensors


def fetch_safetensors_header_info(url: str) -> tuple[int, dict[str, dict[str, Any]]]:
    """Fetch only the first bytes and JSON header using HTTP range requests."""
    prefix_request = urllib.request.Request(
        url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-7"}
    )
    try:
        with urllib.request.urlopen(prefix_request, timeout=60) as response:
            if response.status != 206:
                raise CheckpointMetadataError(
                    f"server did not honor 8-byte range request for {url} "
                    f"(HTTP {response.status}); refusing possible full weight download"
                )
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith("bytes 0-7/"):
                raise CheckpointMetadataError(
                    f"unexpected Content-Range for Safetensors prefix: {content_range!r}"
                )
            prefix = response.read(9)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise CheckpointMetadataError(f"failed to fetch Safetensors prefix {url}: {exc}") from exc
    if len(prefix) != 8:
        raise CheckpointMetadataError(f"short Safetensors prefix from {url}")
    header_length = struct.unpack("<Q", prefix)[0]
    if header_length <= 0 or header_length > MAX_HEADER_BYTES:
        raise CheckpointMetadataError(
            f"Safetensors header size {header_length} outside safe limit"
        )

    end = 7 + header_length
    header_request = urllib.request.Request(
        url, headers={
            "User-Agent": USER_AGENT,
            "Range": f"bytes=8-{end}",
        }
    )
    try:
        with urllib.request.urlopen(header_request, timeout=60) as response:
            if response.status != 206:
                raise CheckpointMetadataError(
                    f"server did not honor header range request for {url} "
                    f"(HTTP {response.status}); refusing possible full weight download"
                )
            expected_range = f"bytes 8-{end}/"
            content_range = response.headers.get("Content-Range", "")
            if not content_range.startswith(expected_range):
                raise CheckpointMetadataError(
                    f"unexpected Safetensors header Content-Range: {content_range!r}"
                )
            header_bytes = _read_limited(response, MAX_HEADER_BYTES)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise CheckpointMetadataError(f"failed to fetch Safetensors header {url}: {exc}") from exc
    if len(header_bytes) != header_length:
        raise CheckpointMetadataError(
            f"short Safetensors header: expected {header_length}, got {len(header_bytes)}"
        )
    return header_length, safetensors_header_from_bytes(prefix + header_bytes)


def fetch_safetensors_header(url: str) -> dict[str, dict[str, Any]]:
    """Compatibility wrapper returning tensor metadata without header length."""
    return fetch_safetensors_header_info(url)[1]


def fetch_safetensors_tensor_payload(
    url: str,
    header_length: int,
    tensor_metadata: dict[str, Any],
    *,
    max_bytes: int = 16 * 1024 * 1024,
) -> bytes:
    """Fetch one bounded tensor payload using its Safetensors data offsets."""
    offsets = tensor_metadata.get("data_offsets")
    if not isinstance(offsets, list) or len(offsets) != 2:
        raise CheckpointMetadataError("tensor metadata has no valid data_offsets")
    start, end = offsets
    if not all(isinstance(value, int) for value in offsets) or start < 0 or end <= start:
        raise CheckpointMetadataError(f"invalid tensor payload offsets: {offsets}")
    byte_count = end - start
    if byte_count > max_bytes:
        raise CheckpointMetadataError(
            f"tensor payload ({byte_count} bytes) exceeds bounded read limit ({max_bytes})"
        )
    range_start = 8 + header_length + start
    range_end = 8 + header_length + end - 1
    request = urllib.request.Request(
        url, headers={
            "User-Agent": USER_AGENT,
            "Range": f"bytes={range_start}-{range_end}",
        }
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206:
                raise CheckpointMetadataError(
                    f"server did not honor tensor byte range for {url} "
                    f"(HTTP {response.status}); refusing full shard download"
                )
            content_range = response.headers.get("Content-Range", "")
            expected = f"bytes {range_start}-{range_end}/"
            if not content_range.startswith(expected):
                raise CheckpointMetadataError(
                    f"unexpected tensor Content-Range: {content_range!r}"
                )
            payload = _read_limited(response, max_bytes)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise CheckpointMetadataError(f"failed to fetch tensor bytes from {url}: {exc}") from exc
    if len(payload) != byte_count:
        raise CheckpointMetadataError(
            f"short tensor payload: expected {byte_count}, got {len(payload)}"
        )
    return payload


def safetensors_tensor_slice_range(
    header_length: int,
    tensor_metadata: dict[str, Any],
    relative_offset: int,
    byte_count: int,
) -> tuple[int, int]:
    """Return inclusive file-byte range for a bounded slice inside one tensor."""
    offsets = tensor_metadata.get("data_offsets")
    if not isinstance(offsets, list) or len(offsets) != 2:
        raise CheckpointMetadataError("tensor metadata has no valid data_offsets")
    start, end = offsets
    if (
        not isinstance(header_length, int) or header_length <= 0
        or not all(isinstance(value, int) for value in offsets)
        or start < 0 or end <= start
    ):
        raise CheckpointMetadataError("invalid Safetensors header length or data offsets")
    if not isinstance(relative_offset, int) or relative_offset < 0:
        raise CheckpointMetadataError("tensor slice relative_offset must be non-negative")
    if not isinstance(byte_count, int) or byte_count <= 0:
        raise CheckpointMetadataError("tensor slice byte_count must be positive")
    tensor_bytes = end - start
    if relative_offset + byte_count > tensor_bytes:
        raise CheckpointMetadataError(
            f"tensor slice [{relative_offset}, {relative_offset + byte_count}) "
            f"exceeds tensor payload size {tensor_bytes}"
        )
    file_start = 8 + header_length + start + relative_offset
    file_end = file_start + byte_count - 1
    return file_start, file_end


def fetch_safetensors_tensor_slice_payload(
    url: str,
    header_length: int,
    tensor_metadata: dict[str, Any],
    relative_offset: int,
    byte_count: int,
    *,
    max_bytes: int = 8 * 1024 * 1024,
) -> bytes:
    """Fetch a bounded region of a tensor payload, e.g. one embedding row."""
    if byte_count > max_bytes:
        raise CheckpointMetadataError(
            f"tensor slice ({byte_count} bytes) exceeds bounded read limit ({max_bytes})"
        )
    range_start, range_end = safetensors_tensor_slice_range(
        header_length, tensor_metadata, relative_offset, byte_count
    )
    request = urllib.request.Request(
        url, headers={
            "User-Agent": USER_AGENT,
            "Range": f"bytes={range_start}-{range_end}",
        }
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            if response.status != 206:
                raise CheckpointMetadataError(
                    f"server did not honor tensor slice range for {url} "
                    f"(HTTP {response.status}); refusing full shard download"
                )
            content_range = response.headers.get("Content-Range", "")
            expected = f"bytes {range_start}-{range_end}/"
            if not content_range.startswith(expected):
                raise CheckpointMetadataError(
                    f"unexpected tensor slice Content-Range: {content_range!r}"
                )
            payload = _read_limited(response, max_bytes)
    except (urllib.error.URLError, TimeoutError) as exc:
        raise CheckpointMetadataError(
            f"failed to fetch tensor slice from {url}: {exc}"
        ) from exc
    if len(payload) != byte_count:
        raise CheckpointMetadataError(
            f"short tensor slice: expected {byte_count}, got {len(payload)}"
        )
    return payload


def _config_dimensions(config: dict[str, Any]) -> dict[str, int]:
    required = (
        "hidden_size", "num_hidden_layers", "num_attention_heads",
        "num_key_value_heads", "num_experts", "num_experts_per_tok",
        "moe_intermediate_size", "max_position_embeddings",
    )
    missing = [key for key in required if key not in config]
    if missing:
        raise CheckpointMetadataError(f"config missing required dimensions: {missing}")
    head_dim = config.get("head_dim")
    if head_dim is None:
        head_dim = config["hidden_size"] // config["num_attention_heads"]
    dimensions = {
        "hidden_size": int(config["hidden_size"]),
        "layers": int(config["num_hidden_layers"]),
        "attention_heads": int(config["num_attention_heads"]),
        "kv_heads": int(config["num_key_value_heads"]),
        "head_dim": int(head_dim),
        "experts": int(config["num_experts"]),
        "top_k": int(config["num_experts_per_tok"]),
        "expert_intermediate": int(config["moe_intermediate_size"]),
        "max_context": int(config["max_position_embeddings"]),
    }
    if config.get("model_type") != "qwen3_moe":
        raise CheckpointMetadataError(
            f"expected model_type qwen3_moe, got {config.get('model_type')!r}"
        )
    if any(value <= 0 for value in dimensions.values()):
        raise CheckpointMetadataError("checkpoint contains non-positive model dimensions")
    return dimensions


def validate_checkpoint_metadata(
    config: dict[str, Any],
    weight_map: dict[str, str],
    headers_by_shard: dict[str, dict[str, dict[str, Any]]],
    *,
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = DEFAULT_REVISION,
    total_size: int | None = None,
) -> dict[str, Any]:
    """Cross-check the config, index and shard headers and return a JSON report."""
    dims = _config_dimensions(config)
    if not weight_map:
        raise CheckpointMetadataError("Safetensors index contains no tensors")
    shards = sorted(set(weight_map.values()))
    if set(shards) != set(headers_by_shard):
        raise CheckpointMetadataError(
            "fetched shard headers do not match shard names in the weight index"
        )

    actual: dict[str, tuple[str, dict[str, Any]]] = {}
    for shard, tensors in headers_by_shard.items():
        for name, metadata in tensors.items():
            if name in actual:
                raise CheckpointMetadataError(f"tensor appears in multiple shards: {name}")
            actual[name] = (shard, metadata)

    missing = sorted(set(weight_map) - set(actual))
    misplaced = sorted(
        name for name, shard in weight_map.items()
        if name in actual and actual[name][0] != shard
    )
    if missing or misplaced:
        raise CheckpointMetadataError(
            f"index/header mismatch: {len(missing)} missing, {len(misplaced)} misplaced"
        )
    extra = sorted(set(actual) - set(weight_map))
    if extra:
        raise CheckpointMetadataError(
            f"shard headers contain {len(extra)} tensors absent from the index"
        )

    def shape_of(name: str) -> list[int]:
        if name not in actual:
            raise CheckpointMetadataError(f"required tensor not found: {name}")
        return actual[name][1]["shape"]

    hidden = dims["hidden_size"]
    q_width = dims["attention_heads"] * dims["head_dim"]
    kv_width = dims["kv_heads"] * dims["head_dim"]
    intermediate = dims["expert_intermediate"]
    expert_count = dims["experts"]
    expected_shapes = {
        "model.layers.0.self_attn.q_proj.weight": [q_width, hidden],
        "model.layers.0.self_attn.k_proj.weight": [kv_width, hidden],
        "model.layers.0.self_attn.v_proj.weight": [kv_width, hidden],
        "model.layers.0.self_attn.o_proj.weight": [hidden, q_width],
        "model.layers.0.mlp.gate.weight": [expert_count, hidden],
        "model.layers.0.mlp.experts.0.gate_proj.weight": [intermediate, hidden],
        "model.layers.0.mlp.experts.0.up_proj.weight": [intermediate, hidden],
        "model.layers.0.mlp.experts.0.down_proj.weight": [hidden, intermediate],
    }
    observed_shapes = {}
    for name, expected in expected_shapes.items():
        observed = shape_of(name)
        if observed != expected:
            raise CheckpointMetadataError(
                f"tensor shape mismatch for {name}: expected {expected}, got {observed}"
            )
        observed_shapes[name] = observed

    expert_pattern = re.compile(
        r"^model\.layers\.(\d+)\.mlp\.experts\.(\d+)\."
        r"(gate_proj|up_proj|down_proj)\.weight$"
    )
    expert_tensors: dict[tuple[int, int], set[str]] = {}
    for name in actual:
        match = expert_pattern.match(name)
        if match:
            layer, expert, projection = match.groups()
            expert_tensors.setdefault((int(layer), int(expert)), set()).add(projection)

    expected_expert_keys = {
        (layer, expert)
        for layer in range(dims["layers"])
        for expert in range(expert_count)
    }
    incomplete_experts = sorted(
        (layer, expert, sorted({"gate_proj", "up_proj", "down_proj"} - projections))
        for (layer, expert), projections in expert_tensors.items()
        if projections != {"gate_proj", "up_proj", "down_proj"}
    )
    if set(expert_tensors) != expected_expert_keys or incomplete_experts:
        expert_name_samples = [name for name in actual if "expert" in name.lower()][:40]
        mlp_name_samples = [name for name in actual if ".mlp." in name.lower()][:20]
        raise CheckpointMetadataError(
            "expert tensor inventory incomplete: "
            f"found {len(expert_tensors)} layer/expert groups; "
            f"expected {len(expected_expert_keys)}; "
            f"incomplete examples={incomplete_experts[:5]}; "
            f"expert name samples={expert_name_samples}; "
            f"MLP name samples={mlp_name_samples}"
        )

    indexed_counts = Counter(weight_map.values())
    dtype_counts = Counter(meta["dtype"] for _, meta in actual.values())
    return {
        "repo_id": repo_id,
        "revision": revision,
        "model_type": config["model_type"],
        "dimensions": dims,
        "kv_bytes_per_token_fp16": (
            dims["layers"] * 2 * dims["kv_heads"] * dims["head_dim"] * 2
        ),
        "query_projection_size": q_width,
        "tensor_count": len(weight_map),
        "shard_count": len(shards),
        "shards": [
            {"file": shard, "tensor_count": indexed_counts[shard]}
            for shard in shards
        ],
        "total_weight_bytes_from_index": total_size,
        "tensor_dtype_counts": dict(sorted(dtype_counts.items())),
        "verified_sample_shapes": observed_shapes,
        "expert_layer_groups_verified": len(expert_tensors),
        "expert_tensors_verified": sum(len(values) for values in expert_tensors.values()),
        "index_header_consistency": "passed",
        "weight_payloads_downloaded": False,
    }


def inspect_checkpoint(repo_id: str, revision: str) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repo_id):
        raise CheckpointMetadataError(f"invalid Hugging Face repo id: {repo_id!r}")
    if not re.fullmatch(r"[A-Fa-f0-9]{40}", revision):
        raise CheckpointMetadataError(
            "revision must be a full 40-character immutable commit SHA"
        )
    base = f"https://huggingface.co/{repo_id}/resolve/{revision}"
    config = fetch_json(f"{base}/config.json")
    index = fetch_json(f"{base}/model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise CheckpointMetadataError("Safetensors index has no weight_map object")
    shard_names = sorted(set(weight_map.values()))
    headers: dict[str, dict[str, dict[str, Any]]] = {}
    for shard in shard_names:
        if not isinstance(shard, str) or "/" in shard or not shard.endswith(".safetensors"):
            raise CheckpointMetadataError(f"unsafe shard filename in index: {shard!r}")
        headers[shard] = fetch_safetensors_header(f"{base}/{shard}")
    metadata = index.get("metadata", {})
    total_size = metadata.get("total_size") if isinstance(metadata, dict) else None
    report = validate_checkpoint_metadata(
        config, weight_map, headers, repo_id=repo_id,
        revision=revision, total_size=total_size,
    )
    report["source_files"] = [
        "config.json", "model.safetensors.index.json",
        "Safetensors headers only (range requests)",
    ]
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = inspect_checkpoint(args.repo_id, args.revision)
    except CheckpointMetadataError as exc:
        print(f"checkpoint metadata validation failed: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
