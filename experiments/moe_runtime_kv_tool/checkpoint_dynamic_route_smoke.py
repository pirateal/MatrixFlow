#!/usr/bin/env python3
"""Compare INT4 and rank-32 expert-local hybrid for two real per-token routes.

The first token is the original deterministic activation; the second is the
first independently seeded held-out activation. The real checkpoint router is
run separately for each token. Only the union of selected expert tensors is
range-fetched. This is still a single MoE layer, not transformer inference.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from checkpoint_metadata import (
    DEFAULT_REPO_ID,
    DEFAULT_REVISION,
    CheckpointMetadataError,
    _config_dimensions,
    fetch_json,
)
from checkpoint_sparse_layer_smoke import _get_tensor, select_topk
from checkpoint_matrixflow_fp4_lattice_smoke import (
    _expert_local_lattice_batch,
    _load_projection_bank,
    output_metrics,
)


def run_dynamic_route_smoke(
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = DEFAULT_REVISION,
    layer: int = 0,
    seed: int = 20261228,
    rank: int = 32,
    max_union_experts: int = 24,
) -> dict[str, Any]:
    from matrixflow_int4 import pack_signed_int4, packed_int4_linear_groupwise
    from matrixflow_moe_lattice import _expert_residual_view

    torch.set_num_threads(max(1, min(4, __import__("os").cpu_count() or 1)))
    base = f"https://huggingface.co/{repo_id}/resolve/{revision}"
    config = fetch_json(f"{base}/config.json")
    dims = _config_dimensions(config)
    hidden = dims["hidden_size"]
    intermediate = dims["expert_intermediate"]
    top_k = dims["top_k"]
    experts = dims["experts"]
    if not 0 <= layer < dims["layers"]:
        raise CheckpointMetadataError(f"layer must be in [0, {dims['layers'] - 1}]")
    if rank not in (32,):
        raise CheckpointMetadataError("this bounded follow-up is pinned to the validated rank-32 lattice")
    if config.get("hidden_act", "silu") != "silu":
        raise CheckpointMetadataError("only SiLU expert activation is supported")
    if config.get("scoring_func", "softmax") != "softmax":
        raise CheckpointMetadataError("only softmax router scoring is supported")

    index = fetch_json(f"{base}/model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise CheckpointMetadataError("Safetensors index has no weight_map")

    # Reproduce the exact two activations used in the previous held-out report.
    rng = np.random.default_rng(seed)
    original = rng.standard_normal(hidden, dtype=np.float32) * np.float32(0.025)
    heldout_rng = torch.Generator(device="cpu").manual_seed(seed + 1)
    heldout = torch.randn((1, hidden), generator=heldout_rng, dtype=torch.float32) * 0.025
    inputs = torch.cat(
        [torch.from_numpy(original.copy()).unsqueeze(0), heldout], dim=0
    ).contiguous()

    header_cache: dict[str, tuple[int, dict[str, dict[str, Any]]]] = {}
    router_name = f"model.layers.{layer}.mlp.gate.weight"
    router_np, router_record = _get_tensor(
        base_url=base,
        name=router_name,
        weight_map=weight_map,
        header_cache=header_cache,
        expected_shape=[experts, hidden],
        max_bytes=2 * 1024 * 1024,
    )
    router = torch.from_numpy(np.ascontiguousarray(router_np))
    route_ids: list[list[int]] = []
    route_weights: list[list[float]] = []
    for token in inputs:
        logits = router @ token
        ids, weights = select_topk(
            logits.numpy(),
            top_k,
            norm_topk_prob=bool(config.get("norm_topk_prob", True)),
            routed_scaling_factor=float(config.get("routed_scaling_factor", 1.0)),
        )
        route_ids.append(ids.tolist())
        route_weights.append(weights.tolist())

    union = sorted({expert for ids in route_ids for expert in ids})
    if len(union) > max_union_experts:
        return {
            "status": "bounded_union_limit_exceeded",
            "token_count": int(inputs.shape[0]),
            "selected_expert_ids_per_token": route_ids,
            "expert_union_count": len(union),
            "max_union_experts": max_union_experts,
            "full_checkpoint_downloaded": False,
            "reason": "refusing to fetch a larger checkpoint working set in this staged test",
        }

    shapes = {
        "gate_proj": [intermediate, hidden],
        "up_proj": [intermediate, hidden],
        "down_proj": [hidden, intermediate],
    }
    banks = {}
    tensor_records = []
    for projection, shape in shapes.items():
        bank, records = _load_projection_bank(
            base_url=base,
            weight_map=weight_map,
            header_cache=header_cache,
            layer=layer,
            expert_ids=union,
            projection=projection,
            shape=shape,
        )
        banks[projection] = bank
        tensor_records.extend(records)

    expert_to_slot = {expert: index for index, expert in enumerate(union)}
    route_slots = torch.tensor(
        [[expert_to_slot[expert] for expert in ids] for ids in route_ids],
        dtype=torch.long,
    )
    route_tensor = torch.tensor(route_weights, dtype=torch.float32)
    batch = inputs.shape[0]
    union_size = len(union)

    def gather_route(outputs: torch.Tensor) -> torch.Tensor:
        token_indices = torch.arange(batch, dtype=torch.long).unsqueeze(1)
        selected = outputs[token_indices, route_slots]
        return (selected * route_tensor.unsqueeze(-1)).sum(dim=1)

    started = time.perf_counter()
    ref_gate = torch.stack([
        inputs @ banks["gate_proj"][slot].T for slot in range(union_size)
    ], dim=1)
    ref_up = torch.stack([
        inputs @ banks["up_proj"][slot].T for slot in range(union_size)
    ], dim=1)
    ref_hidden = F.silu(ref_gate) * ref_up
    ref_down = torch.stack([
        ref_hidden[:, slot, :] @ banks["down_proj"][slot].T
        for slot in range(union_size)
    ], dim=1)
    dense_routed = gather_route(ref_down)
    dense_seconds = time.perf_counter() - started

    started = time.perf_counter()
    int4_banks = {}
    int4_storage_bytes = 0
    for projection, bank in banks.items():
        out_features, in_features = bank.shape[1:]
        packed = pack_signed_int4(
            bank.reshape(union_size * out_features, in_features),
            group_size=128,
        )
        int4_banks[projection] = packed
        int4_storage_bytes += packed.storage_nbytes

    def int4_batch_for_projection(
        projection: str,
        values: torch.Tensor,
        out_features: int,
    ) -> torch.Tensor:
        packed = int4_banks[projection]
        return torch.stack([
            packed_int4_linear_groupwise(
                values,
                _expert_residual_view(packed, slot, out_features),
            )
            for slot in range(union_size)
        ], dim=1)

    int4_gate = int4_batch_for_projection("gate_proj", inputs, intermediate)
    int4_up = int4_batch_for_projection("up_proj", inputs, intermediate)
    int4_hidden = F.silu(int4_gate) * int4_up
    down_packed = int4_banks["down_proj"]
    int4_down = torch.stack([
        packed_int4_linear_groupwise(
            int4_hidden[:, slot, :],
            _expert_residual_view(down_packed, slot, hidden),
        )
        for slot in range(union_size)
    ], dim=1)
    int4_routed = gather_route(int4_down)
    int4_seconds = time.perf_counter() - started

    started = time.perf_counter()
    lat_gate, gate_records = _expert_local_lattice_batch(
        banks["gate_proj"], inputs, rank=rank
    )
    lat_up, up_records = _expert_local_lattice_batch(
        banks["up_proj"], inputs, rank=rank
    )
    lat_hidden = F.silu(lat_gate) * lat_up
    lat_down, down_records = _expert_local_lattice_batch(
        banks["down_proj"], lat_hidden, rank=rank
    )
    lattice_routed = gather_route(lat_down)
    lattice_seconds = time.perf_counter() - started

    lattice_records = {
        "gate_proj": gate_records,
        "up_proj": up_records,
        "down_proj": down_records,
    }
    lattice_storage_bytes = sum(
        item["storage_bytes"]
        for records in lattice_records.values()
        for item in records
    )
    lattice_modes = {
        projection: sorted(set(item["mode"] for item in records))
        for projection, records in lattice_records.items()
    }
    dense_bf16_storage = sum(bank.numel() * 2 for bank in banks.values())
    payload_bytes = sum(item["payload_bytes"] for item in tensor_records)
    per_token = []
    for token_index in range(batch):
        per_token.append({
            "token_index": token_index,
            "expert_ids": route_ids[token_index],
            "signed_int4": output_metrics(
                dense_routed[token_index], int4_routed[token_index]
            ),
            "rank32_expert_local_hybrid": output_metrics(
                dense_routed[token_index], lattice_routed[token_index]
            ),
        })
    return {
        "status": "completed",
        "repo_id": repo_id,
        "revision": revision,
        "layer": layer,
        "seed": seed,
        "activation_source": "original deterministic vector plus first seeded held-out vector",
        "router": {
            "tensor_name": router_name,
            "dtype": router_record["dtype"],
            "shape": router_record["shape"],
            "payload_bytes": router_record["payload_bytes"],
        },
        "token_count": batch,
        "selected_expert_ids_per_token": route_ids,
        "route_weights_per_token": route_weights,
        "expert_union": union,
        "expert_union_count": union_size,
        "expert_tensor_count": len(tensor_records),
        "expert_weight_payload_bytes": payload_bytes,
        "expert_weight_payload_mib": round(payload_bytes / 1024**2, 4),
        "full_checkpoint_downloaded": False,
        "unique_shard_headers": sorted(header_cache),
        "reference": "real BF16 checkpoint matrices converted to FP32, using each token's own router result",
        "signed_int4_metrics": output_metrics(dense_routed, int4_routed),
        "rank32_expert_local_hybrid_metrics": output_metrics(
            dense_routed, lattice_routed
        ),
        "dense_bf16_working_set_bytes": dense_bf16_storage,
        "signed_int4_working_set_bytes": int4_storage_bytes,
        "signed_int4_storage_ratio_vs_bf16": dense_bf16_storage / max(1, int4_storage_bytes),
        "rank32_hybrid_working_set_bytes": lattice_storage_bytes,
        "rank32_hybrid_storage_ratio_vs_bf16": dense_bf16_storage / max(1, lattice_storage_bytes),
        "rank32_hybrid_modes": lattice_modes,
        "per_token_metrics": per_token,
        "timings_seconds": {
            "dense_reference": dense_seconds,
            "signed_int4": int4_seconds,
            "rank32_hybrid_decomposition_and_forward": lattice_seconds,
            "note": "CPU reference timings include Python and per-expert decomposition overhead; not a throughput benchmark",
        },
        "scope": "two token, one layer, actual per-token top-8 routes; not full transformer inference",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--max-union-experts", type=int, default=24)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        repo_root = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(repo_root / "experiments" / "moe_expert_v1"))
        report = run_dynamic_route_smoke(
            repo_id=args.repo_id,
            revision=args.revision,
            layer=args.layer,
            seed=args.seed,
            max_union_experts=args.max_union_experts,
        )
    except (CheckpointMetadataError, RuntimeError, ValueError) as exc:
        print(f"dynamic route smoke failed: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
