#!/usr/bin/env python3
"""Measure bounded expert-residency behaviour against real Qwen3 router traces.

The trace is generated from the real layer router and deterministic synthetic
activation vectors. Expert MLP weights are not downloaded or executed. The
simulator models LRU residency of complete expert payloads; it is not a claim
about hardware cache hits or measured DRAM traffic.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

from checkpoint_metadata import (
    DEFAULT_REPO_ID,
    DEFAULT_REVISION,
    CheckpointMetadataError,
    _config_dimensions,
    fetch_json,
)
from checkpoint_sparse_layer_smoke import _get_tensor, select_topk


def simulate_lru(
    routes: list[list[int]], *, capacity: int, expert_bytes: int
) -> dict[str, Any]:
    if capacity <= 0 or expert_bytes <= 0:
        raise ValueError("capacity and expert_bytes must be positive")
    resident: OrderedDict[int, None] = OrderedDict()
    hits = misses = evictions = 0
    for route in routes:
        for expert_id in route:
            if expert_id in resident:
                hits += 1
                resident.move_to_end(expert_id)
            else:
                misses += 1
                if len(resident) >= capacity:
                    resident.popitem(last=False)
                    evictions += 1
                resident[expert_id] = None
    accesses = hits + misses
    return {
        "capacity_experts": capacity,
        "expert_payload_bytes": expert_bytes,
        "accesses": accesses,
        "hits": hits,
        "misses": misses,
        "hit_rate": hits / accesses if accesses else 0.0,
        "evictions": evictions,
        "modelled_backing_payload_bytes": misses * expert_bytes,
        "final_resident_expert_ids_lru_to_mru": list(resident.keys()),
    }


def collect_router_trace(
    repo_id: str, revision: str, layer: int, seed: int, token_count: int
) -> tuple[dict[str, Any], list[list[int]], int]:
    if token_count <= 0 or token_count > 256:
        raise CheckpointMetadataError("token_count must be between 1 and 256")
    base = f"https://huggingface.co/{repo_id}/resolve/{revision}"
    config = fetch_json(f"{base}/config.json")
    dims = _config_dimensions(config)
    if not 0 <= layer < dims["layers"]:
        raise CheckpointMetadataError("layer index outside model")
    index = fetch_json(f"{base}/model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise CheckpointMetadataError("Safetensors index has no weight_map")
    router, record = _get_tensor(
        base_url=base,
        name=f"model.layers.{layer}.mlp.gate.weight",
        weight_map=weight_map,
        header_cache={},
        expected_shape=[dims["experts"], dims["hidden_size"]],
        max_bytes=4 * 1024 * 1024,
    )
    rng = np.random.default_rng(seed)
    activations = rng.standard_normal(
        (token_count, dims["hidden_size"]), dtype=np.float32
    ) * np.float32(0.025)
    routes = []
    for activation in activations:
        ids, _ = select_topk(
            router @ activation,
            dims["top_k"],
            norm_topk_prob=bool(config.get("norm_topk_prob", True)),
            routed_scaling_factor=float(config.get("routed_scaling_factor", 1.0)),
        )
        routes.append(ids.tolist())

    # Qwen3 expert projections are gate/up [intermediate, hidden] and
    # down [hidden, intermediate]. Use the router dtype's element size only
    # as a fallback; the model's expert weights are verified BF16 by the
    # existing sparse-layer smoke. Report the assumed payload explicitly.
    expert_bytes = 3 * dims["hidden_size"] * dims["expert_intermediate"] * 2
    metadata = {
        "repo_id": repo_id,
        "revision": revision,
        "layer": layer,
        "router_tensor": record,
        "experts": dims["experts"],
        "top_k": dims["top_k"],
        "hidden_size": dims["hidden_size"],
        "expert_intermediate_size": dims["expert_intermediate"],
        "expert_weight_dtype_assumption": "BF16 (2 bytes/element), consistent with existing checkpoint smoke",
        "expert_payload_bytes": expert_bytes,
    }
    return metadata, routes, expert_bytes


def build_report(
    metadata: dict[str, Any], routes: list[list[int]], expert_bytes: int
) -> dict[str, Any]:
    capacities = [1, 2, 4, 8, 16]
    results = [
        simulate_lru(routes, capacity=capacity, expert_bytes=expert_bytes)
        for capacity in capacities
    ]
    return {
        "status": "completed",
        "model": metadata,
        "trace": {
            "source": "actual checkpoint layer router applied to deterministic synthetic activations",
            "token_count": len(routes),
            "selected_expert_ids_per_token": routes,
            "total_expert_accesses": sum(map(len, routes)),
            "unique_experts": len({expert for route in routes for expert in route}),
        },
        "simulator": {
            "policy": "LRU",
            "capacity_unit": "complete expert payloads",
            "results": results,
            "interpretation": "modelled expert-payload loads from a backing tier; not measured DRAM traffic or hardware cache events",
        },
        "scope": "one MoE layer; router-derived routes; expert weights are not downloaded or executed; no inference speedup is claimed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        metadata, routes, expert_bytes = collect_router_trace(
            args.repo_id, args.revision, args.layer, args.seed, args.tokens
        )
        report = build_report(metadata, routes, expert_bytes)
    except (CheckpointMetadataError, ValueError) as exc:
        print(f"expert residency experiment failed: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
