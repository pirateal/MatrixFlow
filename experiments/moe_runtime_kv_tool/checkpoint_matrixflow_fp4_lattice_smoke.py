#!/usr/bin/env python3
"""Compare MatrixFlow signed-INT4 and shared-expert lattice with real Qwen3 weights.

The runner fetches only the real layer-0 router and selected top-k expert
weights. It compares each projection and the full expert block against a BF16
checkpoint reference after FP32 conversion. No model payload beyond these
selected matrices is downloaded.
"""
from __future__ import annotations

import argparse
import json
import math
import os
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


def output_metrics(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, float]:
    ref = reference.detach().to(torch.float32).reshape(-1)
    got = candidate.detach().to(torch.float32).reshape(-1)
    if ref.shape != got.shape:
        raise CheckpointMetadataError(
            f"output shape mismatch: reference={tuple(ref.shape)}, candidate={tuple(got.shape)}"
        )
    difference = got - ref
    ref_norm = torch.linalg.vector_norm(ref).clamp_min(1e-12)
    got_norm = torch.linalg.vector_norm(got).clamp_min(1e-12)
    cosine = torch.dot(ref, got) / (ref_norm * got_norm)
    return {
        "max_abs_error": float(difference.abs().max().item()),
        "rmse": float(torch.sqrt(torch.mean(difference.square())).item()),
        "relative_l2_error": float((torch.linalg.vector_norm(difference) / ref_norm).item()),
        "cosine_similarity": float(cosine.item()),
    }


def _load_projection_bank(
    *,
    base_url: str,
    weight_map: dict[str, str],
    header_cache: dict,
    layer: int,
    expert_ids: list[int],
    projection: str,
    shape: list[int],
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    from checkpoint_sparse_layer_smoke import _get_tensor

    arrays = []
    records = []
    for expert_id in expert_ids:
        name = f"model.layers.{layer}.mlp.experts.{expert_id}.{projection}.weight"
        array, record = _get_tensor(
            base_url=base_url,
            name=name,
            weight_map=weight_map,
            header_cache=header_cache,
            expected_shape=shape,
            max_bytes=16 * 1024 * 1024,
        )
        arrays.append(array)
        records.append(record)
    bank = torch.from_numpy(np.ascontiguousarray(np.stack(arrays))).to(torch.float32)
    return bank, records


def _per_expert_int4_projection(
    inputs: torch.Tensor,
    packed,
    out_features: int,
) -> torch.Tensor:
    from matrixflow_moe_lattice import _expert_residual_view
    from matrixflow_int4 import packed_int4_linear_groupwise

    outputs = []
    for expert_index in range(packed.shape[0] // out_features):
        view = _expert_residual_view(packed, expert_index, out_features)
        outputs.append(packed_int4_linear_groupwise(inputs, view))
    return torch.stack(outputs)


def _decompose_and_run_projection(
    weights: torch.Tensor,
    inputs: torch.Tensor,
    *,
    tile_out: int = 64,
    tile_in: int = 128,
    rank_out: int = 8,
    rank_in: int = 8,
) -> tuple[torch.Tensor, dict[str, Any], float, torch.Tensor]:
    from matrixflow_moe_lattice import (
        decompose_expert_bank,
        multi_expert_lattice_forward,
        multi_expert_storage_report,
    )

    common = {
        "tile_out": tile_out,
        "tile_in": tile_in,
        "rank_out": rank_out,
        "rank_in": rank_in,
        "alternating_passes": 0,
        "residual_group_size": 128,
        "base_only_tolerance": 0.01,
        "min_hybrid_error_improvement": 0.10,
        "max_storage_fraction_of_fp16": 0.75,
    }

    # Diagnostic-only path: retain the very compact base even when it fails
    # the quality gate, so its accuracy can be measured rather than hidden.
    started = time.perf_counter()
    diagnostic_lattice = decompose_expert_bank(
        weights, **common, retain_lattice_base_for_calibration=True
    )
    diagnostic_decomposition_seconds = time.perf_counter() - started
    started = time.perf_counter()
    diagnostic_output = multi_expert_lattice_forward(
        inputs, list(range(weights.shape[0])), diagnostic_lattice
    )
    diagnostic_execution_seconds = time.perf_counter() - started
    report = multi_expert_storage_report(diagnostic_lattice)
    report["diagnostic_base_decomposition_seconds"] = diagnostic_decomposition_seconds
    report["diagnostic_base_execution_seconds"] = diagnostic_execution_seconds
    report["diagnostic_base_storage_bytes"] = report["total_storage_bytes"]

    # Normal policy path: let the existing quality/storage selector decide
    # between a shared lattice+INT4 residual and the plain INT4 fallback.
    started = time.perf_counter()
    selected_lattice = decompose_expert_bank(
        weights, **common, retain_lattice_base_for_calibration=False
    )
    selection_seconds = time.perf_counter() - started
    started = time.perf_counter()
    selected_output = multi_expert_lattice_forward(
        inputs, list(range(weights.shape[0])), selected_lattice
    )
    selected_execution_seconds = time.perf_counter() - started
    selected_report = multi_expert_storage_report(selected_lattice)
    report["default_selector"] = {
        "mode": selected_lattice.mode,
        "selected_relative_error": selected_lattice.selected_relative_error,
        "int4_baseline_relative_error": selected_lattice.int4_baseline_relative_error,
        "storage_bytes": selected_lattice.storage_nbytes,
        "storage_ratio_vs_bf16": selected_report["storage_ratio_vs_fp16"],
        "selection_seconds": selection_seconds,
        "execution_seconds": selected_execution_seconds,
    }
    return diagnostic_output, report, (
        diagnostic_decomposition_seconds + selection_seconds
    ), selected_output


def _expert_local_lattice_projection(
    weights: torch.Tensor,
    inputs: torch.Tensor,
    *,
    rank: int,
    retain_base_for_diagnostics: bool,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Fit one independent lattice per expert; inputs may be shared or per-expert."""
    from matrixflow_moe_lattice import (
        decompose_expert_bank,
        multi_expert_lattice_forward,
        multi_expert_storage_report,
    )

    outputs = []
    records = []
    for expert_index in range(weights.shape[0]):
        local_weights = weights[expert_index:expert_index + 1].contiguous()
        lattice = decompose_expert_bank(
            local_weights,
            tile_out=64,
            tile_in=128,
            rank_out=rank,
            rank_in=rank,
            alternating_passes=0,
            residual_group_size=128,
            base_only_tolerance=0.01,
            min_hybrid_error_improvement=0.10,
            max_storage_fraction_of_fp16=0.75,
            retain_lattice_base_for_calibration=retain_base_for_diagnostics,
        )
        local_input = inputs if inputs.ndim == 1 else inputs[expert_index]
        output = multi_expert_lattice_forward(
            local_input, [0], lattice
        ).reshape(-1, weights.shape[1])[0]
        outputs.append(output)
        storage = multi_expert_storage_report(lattice)
        records.append({
            "expert_index_within_selected_topk": expert_index,
            "mode": lattice.mode,
            "base_relative_error": lattice.base_relative_error,
            "selected_relative_error": lattice.selected_relative_error,
            "int4_baseline_relative_error": lattice.int4_baseline_relative_error,
            "storage_bytes": lattice.storage_nbytes,
            "storage_ratio_vs_fp16": storage["storage_ratio_vs_fp16"],
        })
    return torch.stack(outputs), records


def _expert_local_lattice_batch(
    weights: torch.Tensor,
    inputs: torch.Tensor,
    *,
    rank: int,
    retain_base_for_diagnostics: bool = False,
) -> tuple[torch.Tensor, list[dict[str, Any]]]:
    """Apply an independently fitted expert lattice across a fixed-route batch.

    For gate/up, inputs are [batch, in_features] and shared across experts.
    For down, inputs are [batch, top_k, intermediate_features].
    """
    from matrixflow_moe_lattice import (
        decompose_expert_bank,
        multi_expert_lattice_forward,
        multi_expert_storage_report,
    )

    if inputs.ndim not in (2, 3):
        raise ValueError("batch input must be [batch,in] or [batch,top_k,in]")
    if inputs.shape[0] <= 0 or inputs.shape[-1] != weights.shape[-1]:
        raise ValueError("batch input shape does not match local expert weight bank")
    if inputs.ndim == 3 and inputs.shape[1] != weights.shape[0]:
        raise ValueError("per-expert batch top-k dimension does not match weight bank")

    outputs = []
    records = []
    for expert_index in range(weights.shape[0]):
        lattice = decompose_expert_bank(
            weights[expert_index:expert_index + 1].contiguous(),
            tile_out=64,
            tile_in=128,
            rank_out=rank,
            rank_in=rank,
            alternating_passes=0,
            residual_group_size=128,
            base_only_tolerance=0.01,
            min_hybrid_error_improvement=0.10,
            max_storage_fraction_of_fp16=0.75,
            retain_lattice_base_for_calibration=retain_base_for_diagnostics,
        )
        local_input = (
            inputs if inputs.ndim == 2 else inputs[:, expert_index, :]
        )
        local_output = multi_expert_lattice_forward(
            local_input, [0], lattice
        )[:, 0, :]
        outputs.append(local_output)
        storage = multi_expert_storage_report(lattice)
        records.append({
            "expert_index_within_selected_topk": expert_index,
            "mode": lattice.mode,
            "selected_relative_error": lattice.selected_relative_error,
            "int4_baseline_relative_error": lattice.int4_baseline_relative_error,
            "storage_bytes": lattice.storage_nbytes,
            "storage_ratio_vs_fp16": storage["storage_ratio_vs_fp16"],
        })
    return torch.stack(outputs, dim=1), records


def run_matrixflow_comparison(
    repo_id: str = DEFAULT_REPO_ID,
    revision: str = DEFAULT_REVISION,
    layer: int = 0,
    seed: int = 20261228,
    rank: int = 8,
) -> dict[str, Any]:
    if torch.cuda.is_available():
        # This experiment is intentionally a CPU reference.
        torch.set_default_device("cpu")
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

    base_url = f"https://huggingface.co/{repo_id}/resolve/{revision}"
    config = fetch_json(f"{base_url}/config.json")
    dims = _config_dimensions(config)
    if not 0 <= layer < dims["layers"]:
        raise CheckpointMetadataError(f"layer must be in [0, {dims['layers'] - 1}]")
    if config.get("hidden_act", "silu") != "silu":
        raise CheckpointMetadataError("expected SiLU expert activation")
    if config.get("scoring_func", "softmax") != "softmax":
        raise CheckpointMetadataError("only softmax router scoring is implemented here")

    index = fetch_json(f"{base_url}/model.safetensors.index.json")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict):
        raise CheckpointMetadataError("Safetensors index has no weight_map")

    hidden = dims["hidden_size"]
    intermediate = dims["expert_intermediate"]
    top_k = dims["top_k"]
    experts = dims["experts"]
    if 2048 % 128 or intermediate % 128:
        raise CheckpointMetadataError("projection dimensions must align with signed-INT4 group size 128")

    header_cache: dict[str, tuple[int, dict[str, dict[str, Any]]]] = {}
    router_name = f"model.layers.{layer}.mlp.gate.weight"
    router_np, router_record = _get_tensor(
        base_url=base_url,
        name=router_name,
        weight_map=weight_map,
        header_cache=header_cache,
        expected_shape=[experts, hidden],
        max_bytes=2 * 1024 * 1024,
    )

    rng = np.random.default_rng(seed)
    activation_np = rng.standard_normal(hidden, dtype=np.float32) * np.float32(0.025)
    activation = torch.from_numpy(activation_np.copy())
    router = torch.from_numpy(np.ascontiguousarray(router_np))
    router_logits = router @ activation
    selected_ids, selected_weights = select_topk(
        router_logits.numpy(),
        top_k,
        norm_topk_prob=bool(config.get("norm_topk_prob", True)),
        routed_scaling_factor=float(config.get("routed_scaling_factor", 1.0)),
    )
    expert_ids = selected_ids.tolist()
    route = torch.from_numpy(selected_weights.copy())

    expected_shapes = {
        "gate_proj": [intermediate, hidden],
        "up_proj": [intermediate, hidden],
        "down_proj": [hidden, intermediate],
    }
    banks: dict[str, torch.Tensor] = {}
    tensor_records = [router_record]
    for projection, shape in expected_shapes.items():
        bank, records = _load_projection_bank(
            base_url=base_url,
            weight_map=weight_map,
            header_cache=header_cache,
            layer=layer,
            expert_ids=expert_ids,
            projection=projection,
            shape=shape,
        )
        banks[projection] = bank
        tensor_records.extend(records)

    reference_started = time.perf_counter()
    gate_ref = torch.stack([banks["gate_proj"][i] @ activation for i in range(top_k)])
    up_ref = torch.stack([banks["up_proj"][i] @ activation for i in range(top_k)])
    hidden_ref = F.silu(gate_ref) * up_ref
    down_ref = torch.stack([
        banks["down_proj"][i] @ hidden_ref[i] for i in range(top_k)
    ])
    weighted_reference = (down_ref * route.unsqueeze(1)).sum(dim=0)
    reference_seconds = time.perf_counter() - reference_started

    int4_outputs: dict[str, torch.Tensor] = {}
    int4_reports: dict[str, Any] = {}
    int4_packed: dict[str, Any] = {}
    int4_started = time.perf_counter()
    from matrixflow_int4 import pack_signed_int4, packed_int4_linear_groupwise
    from matrixflow_moe_lattice import (
        _expert_residual_view,
        decompose_expert_bank,
        multi_expert_lattice_forward,
        multi_expert_storage_report,
    )

    for projection, bank in banks.items():
        out_features, in_features = bank.shape[1:]
        flattened = bank.reshape(top_k * out_features, in_features)
        packed = pack_signed_int4(flattened, group_size=128)
        int4_packed[projection] = packed
        projection_input = activation if projection != "down_proj" else hidden_ref
        if projection == "down_proj":
            output = torch.stack([
                packed_int4_linear_groupwise(
                    projection_input[expert_index],
                    _expert_residual_view(packed, expert_index, out_features),
                )
                for expert_index in range(top_k)
            ])
        else:
            output = _per_expert_int4_projection(
                projection_input, packed, out_features
            )
        int4_outputs[projection] = output
        int4_reports[projection] = {
            "packed_storage_bytes": packed.storage_nbytes,
            "dense_bf16_storage_bytes": flattened.numel() * 2,
            "storage_ratio_vs_bf16": (
                flattened.numel() * 2 / max(1, packed.storage_nbytes)
            ),
        }

    gate_i4 = int4_outputs["gate_proj"]
    up_i4 = int4_outputs["up_proj"]
    hidden_i4 = F.silu(gate_i4) * up_i4
    down_i4 = torch.stack([
        packed_int4_linear_groupwise(
            hidden_i4[expert_index],
            _expert_residual_view(
                int4_packed["down_proj"], expert_index,
                banks["down_proj"].shape[1],
            ),
        )
        for expert_index in range(top_k)
    ])
    weighted_int4 = (down_i4 * route.unsqueeze(1)).sum(dim=0)
    int4_seconds = time.perf_counter() - int4_started

    lattice_outputs: dict[str, torch.Tensor] = {}
    lattice_policy_outputs: dict[str, torch.Tensor] = {}
    lattice_reports: dict[str, Any] = {}
    lattice_started = time.perf_counter()
    for projection in ("gate_proj", "up_proj"):
        diagnostic_output, report, _, policy_output = _decompose_and_run_projection(
            banks[projection], activation,
            rank_out=rank, rank_in=rank,
        )
        lattice_outputs[projection] = diagnostic_output
        lattice_policy_outputs[projection] = policy_output
        lattice_reports[projection] = report

    gate_lat = lattice_outputs["gate_proj"]
    up_lat = lattice_outputs["up_proj"]
    hidden_lat = F.silu(gate_lat) * up_lat
    gate_policy = lattice_policy_outputs["gate_proj"]
    up_policy = lattice_policy_outputs["up_proj"]
    hidden_policy = F.silu(gate_policy) * up_policy

    lattice_common = {
        "tile_out": 64,
        "tile_in": 128,
        "rank_out": rank,
        "rank_in": rank,
        "alternating_passes": 0,
        "residual_group_size": 128,
        "base_only_tolerance": 0.01,
        "min_hybrid_error_improvement": 0.10,
        "max_storage_fraction_of_fp16": 0.75,
    }
    down_lattice_started = time.perf_counter()
    down_lattice = decompose_expert_bank(
        banks["down_proj"],
        **lattice_common,
        retain_lattice_base_for_calibration=True,
    )
    down_lattice_decomposition_seconds = time.perf_counter() - down_lattice_started
    per_expert_ids = torch.arange(top_k, dtype=torch.long).unsqueeze(1)

    down_forward_started = time.perf_counter()
    down_lat = multi_expert_lattice_forward(
        hidden_lat, per_expert_ids, down_lattice
    ).squeeze(1)
    down_forward_seconds = time.perf_counter() - down_forward_started
    down_teacher_lattice = multi_expert_lattice_forward(
        hidden_ref, per_expert_ids, down_lattice
    ).squeeze(1)

    down_policy_started = time.perf_counter()
    down_policy_lattice = decompose_expert_bank(
        banks["down_proj"],
        **lattice_common,
        retain_lattice_base_for_calibration=False,
    )
    down_policy_selection_seconds = time.perf_counter() - down_policy_started
    down_policy = multi_expert_lattice_forward(
        hidden_policy, per_expert_ids, down_policy_lattice
    ).squeeze(1)
    down_policy_teacher = multi_expert_lattice_forward(
        hidden_ref, per_expert_ids, down_policy_lattice
    ).squeeze(1)

    down_runtime_report = multi_expert_storage_report(down_lattice)
    down_runtime_report["diagnostic_base_decomposition_seconds"] = down_lattice_decomposition_seconds
    down_runtime_report["diagnostic_base_execution_seconds"] = down_forward_seconds
    down_runtime_report["per_expert_input_execution"] = True
    down_policy_report = multi_expert_storage_report(down_policy_lattice)
    down_runtime_report["default_selector"] = {
        "mode": down_policy_lattice.mode,
        "selected_relative_error": down_policy_lattice.selected_relative_error,
        "int4_baseline_relative_error": down_policy_lattice.int4_baseline_relative_error,
        "storage_bytes": down_policy_lattice.storage_nbytes,
        "storage_ratio_vs_bf16": down_policy_report["storage_ratio_vs_fp16"],
        "selection_seconds": down_policy_selection_seconds,
    }
    lattice_reports["down_proj"] = down_runtime_report

    weighted_lattice = (down_lat * route.unsqueeze(1)).sum(dim=0)
    weighted_policy = (down_policy * route.unsqueeze(1)).sum(dim=0)
    lattice_seconds = time.perf_counter() - lattice_started

    # Expert-local diagnostic: each selected expert receives its own row and
    # column bases instead of sharing a single basis across the selected bank.
    local_started = time.perf_counter()
    gate_local_base, gate_local_base_records = _expert_local_lattice_projection(
        banks["gate_proj"], activation, rank=rank,
        retain_base_for_diagnostics=True,
    )
    up_local_base, up_local_base_records = _expert_local_lattice_projection(
        banks["up_proj"], activation, rank=rank,
        retain_base_for_diagnostics=True,
    )
    hidden_local_base = F.silu(gate_local_base) * up_local_base
    down_local_base, down_local_base_records = _expert_local_lattice_projection(
        banks["down_proj"], hidden_local_base, rank=rank,
        retain_base_for_diagnostics=True,
    )
    weighted_local_base = (down_local_base * route.unsqueeze(1)).sum(dim=0)

    # Run the normal quality/storage selector independently per expert too.
    gate_local_policy, gate_local_policy_records = _expert_local_lattice_projection(
        banks["gate_proj"], activation, rank=rank,
        retain_base_for_diagnostics=False,
    )
    up_local_policy, up_local_policy_records = _expert_local_lattice_projection(
        banks["up_proj"], activation, rank=rank,
        retain_base_for_diagnostics=False,
    )
    hidden_local_policy = F.silu(gate_local_policy) * up_local_policy
    down_local_policy, down_local_policy_records = _expert_local_lattice_projection(
        banks["down_proj"], hidden_local_policy, rank=rank,
        retain_base_for_diagnostics=False,
    )
    weighted_local_policy = (down_local_policy * route.unsqueeze(1)).sum(dim=0)
    local_lattice_seconds = time.perf_counter() - local_started

    # Rank sweep on the same real tensors and input. The base-only candidates
    # are diagnostics only; no accuracy claim is implied by their size.
    rank_sweep_started = time.perf_counter()
    local_rank_sweep: dict[str, Any] = {}
    sweep_dense_bf16_bytes = sum(bank.numel() * 2 for bank in banks.values())
    for sweep_rank in (16, 32):
        if sweep_rank <= rank:
            continue
        gate_sweep, gate_sweep_records = _expert_local_lattice_projection(
            banks["gate_proj"], activation, rank=sweep_rank,
            retain_base_for_diagnostics=True,
        )
        up_sweep, up_sweep_records = _expert_local_lattice_projection(
            banks["up_proj"], activation, rank=sweep_rank,
            retain_base_for_diagnostics=True,
        )
        hidden_sweep = F.silu(gate_sweep) * up_sweep
        down_sweep, down_sweep_records = _expert_local_lattice_projection(
            banks["down_proj"], hidden_sweep, rank=sweep_rank,
            retain_base_for_diagnostics=True,
        )
        weighted_sweep = (down_sweep * route.unsqueeze(1)).sum(dim=0)
        sweep_storage_bytes = sum(
            item["storage_bytes"]
            for group in (gate_sweep_records, up_sweep_records, down_sweep_records)
            for item in group
        )
        local_rank_sweep[str(sweep_rank)] = {
            "rank_out_in": [sweep_rank, sweep_rank],
            "storage_bytes": sweep_storage_bytes,
            "storage_ratio_vs_bf16": sweep_dense_bf16_bytes / max(1, sweep_storage_bytes),
            "end_to_end_metrics": output_metrics(weighted_reference, weighted_sweep),
            "gate_projection_metrics": output_metrics(gate_ref, gate_sweep),
            "up_projection_metrics": output_metrics(up_ref, up_sweep),
            "output_norm": float(torch.linalg.vector_norm(weighted_sweep).item()),
            "expert_base_relative_errors": {
                "gate": [item["base_relative_error"] for item in gate_sweep_records],
                "up": [item["base_relative_error"] for item in up_sweep_records],
                "down": [item["base_relative_error"] for item in down_sweep_records],
            },
        }
    local_rank_sweep_seconds = time.perf_counter() - rank_sweep_started

    # Test the built-in quality/storage selector on the rank-32 expert-local
    # candidate, including its optional INT4 residual and deterministic fallback.
    local_rank32_policy_started = time.perf_counter()
    gate_local32_policy, gate_local32_policy_records = _expert_local_lattice_projection(
        banks["gate_proj"], activation, rank=32,
        retain_base_for_diagnostics=False,
    )
    up_local32_policy, up_local32_policy_records = _expert_local_lattice_projection(
        banks["up_proj"], activation, rank=32,
        retain_base_for_diagnostics=False,
    )
    hidden_local32_policy = F.silu(gate_local32_policy) * up_local32_policy
    down_local32_policy, down_local32_policy_records = _expert_local_lattice_projection(
        banks["down_proj"], hidden_local32_policy, rank=32,
        retain_base_for_diagnostics=False,
    )
    weighted_local32_policy = (
        down_local32_policy * route.unsqueeze(1)
    ).sum(dim=0)
    local_rank32_policy_seconds = time.perf_counter() - local_rank32_policy_started
    local_rank32_policy_records = {
        "gate_proj": gate_local32_policy_records,
        "up_proj": up_local32_policy_records,
        "down_proj": down_local32_policy_records,
    }
    local_rank32_policy_storage = sum(
        item["storage_bytes"]
        for records in local_rank32_policy_records.values()
        for item in records
    )
    local_rank32_policy_modes = {
        projection: sorted(set(item["mode"] for item in records))
        for projection, records in local_rank32_policy_records.items()
    }
    local_rank32_policy_report = {
        "modes": local_rank32_policy_modes,
        "storage_bytes": local_rank32_policy_storage,
        "storage_ratio_vs_bf16": (
            sum(bank.numel() * 2 for bank in banks.values())
            / max(1, local_rank32_policy_storage)
        ),
        "end_to_end_metrics": output_metrics(
            weighted_reference, weighted_local32_policy
        ),
        "gate_projection_metrics": output_metrics(
            gate_ref, gate_local32_policy
        ),
        "up_projection_metrics": output_metrics(
            up_ref, up_local32_policy
        ),
        "seconds": local_rank32_policy_seconds,
    }

    # Held-out activations: keep the selected expert IDs and routing weights
    # fixed to isolate the expert computation from router generalization.
    heldout_started = time.perf_counter()
    heldout_rng = torch.Generator(device="cpu").manual_seed(seed + 1)
    heldout_random = torch.randn(
        (8, hidden), generator=heldout_rng, dtype=torch.float32
    ) * 0.025
    heldout_inputs = torch.cat([activation.unsqueeze(0), heldout_random], dim=0)
    heldout_token_count = int(heldout_inputs.shape[0])

    heldout_gate_ref = torch.stack([
        heldout_inputs @ banks["gate_proj"][expert_index].T
        for expert_index in range(top_k)
    ], dim=1)
    heldout_up_ref = torch.stack([
        heldout_inputs @ banks["up_proj"][expert_index].T
        for expert_index in range(top_k)
    ], dim=1)
    heldout_hidden_ref = F.silu(heldout_gate_ref) * heldout_up_ref
    heldout_down_ref = torch.stack([
        heldout_hidden_ref[:, expert_index, :]
        @ banks["down_proj"][expert_index].T
        for expert_index in range(top_k)
    ], dim=1)
    heldout_reference = (
        heldout_down_ref * route.view(1, top_k, 1)
    ).sum(dim=1)

    heldout_gate_i4 = torch.stack([
        packed_int4_linear_groupwise(
            heldout_inputs,
            _expert_residual_view(
                int4_packed["gate_proj"], expert_index,
                banks["gate_proj"].shape[1],
            ),
        )
        for expert_index in range(top_k)
    ], dim=1)
    heldout_up_i4 = torch.stack([
        packed_int4_linear_groupwise(
            heldout_inputs,
            _expert_residual_view(
                int4_packed["up_proj"], expert_index,
                banks["up_proj"].shape[1],
            ),
        )
        for expert_index in range(top_k)
    ], dim=1)
    heldout_hidden_i4 = F.silu(heldout_gate_i4) * heldout_up_i4
    heldout_down_i4 = torch.stack([
        packed_int4_linear_groupwise(
            heldout_hidden_i4[:, expert_index, :],
            _expert_residual_view(
                int4_packed["down_proj"], expert_index,
                banks["down_proj"].shape[1],
            ),
        )
        for expert_index in range(top_k)
    ], dim=1)
    heldout_int4 = (
        heldout_down_i4 * route.view(1, top_k, 1)
    ).sum(dim=1)

    heldout_gate_local, heldout_gate_records = _expert_local_lattice_batch(
        banks["gate_proj"], heldout_inputs, rank=32,
    )
    heldout_up_local, heldout_up_records = _expert_local_lattice_batch(
        banks["up_proj"], heldout_inputs, rank=32,
    )
    heldout_hidden_local = F.silu(heldout_gate_local) * heldout_up_local
    heldout_down_local, heldout_down_records = _expert_local_lattice_batch(
        banks["down_proj"], heldout_hidden_local, rank=32,
    )
    heldout_local = (
        heldout_down_local * route.view(1, top_k, 1)
    ).sum(dim=1)

    heldout_local_records = {
        "gate_proj": heldout_gate_records,
        "up_proj": heldout_up_records,
        "down_proj": heldout_down_records,
    }
    heldout_local_storage_bytes = sum(
        item["storage_bytes"]
        for records in heldout_local_records.values()
        for item in records
    )
    heldout_local_modes = {
        projection: sorted(set(item["mode"] for item in records))
        for projection, records in heldout_local_records.items()
    }
    heldout_per_token = []
    for token_index in range(heldout_token_count):
        heldout_per_token.append({
            "token_index": token_index,
            "signed_int4": output_metrics(
                heldout_reference[token_index], heldout_int4[token_index]
            ),
            "expert_local_rank32_hybrid": output_metrics(
                heldout_reference[token_index], heldout_local[token_index]
            ),
        })
    # Separately inspect the router's actual top-k choices for every activation.
    # The expert-compute comparison above intentionally kept routing fixed;
    # these measurements show how those random held-out vectors would route.
    heldout_router_routes = []
    original_expert_set = set(expert_ids)
    heldout_expert_union = set()
    for token_index, token_vector in enumerate(heldout_inputs):
        token_logits = router @ token_vector
        token_ids, token_weights = select_topk(
            token_logits.numpy(),
            top_k,
            norm_topk_prob=bool(config.get("norm_topk_prob", True)),
            routed_scaling_factor=float(config.get("routed_scaling_factor", 1.0)),
        )
        token_id_list = token_ids.tolist()
        token_id_set = set(token_id_list)
        heldout_expert_union.update(token_id_set)
        heldout_router_routes.append({
            "token_index": token_index,
            "selected_expert_ids": token_id_list,
            "selected_weights": token_weights.tolist(),
            "overlap_with_original_route": len(token_id_set & original_expert_set),
            "same_route_as_original": token_id_set == original_expert_set,
        })

    heldout_router_report = {
        "router_recomputed_for_all_tokens": True,
        "routing_input_source": "same seeded synthetic activation batch as held-out compute test",
        "original_route_expert_ids": expert_ids,
        "tokens_with_exact_same_expert_set": sum(
            item["same_route_as_original"] for item in heldout_router_routes
        ),
        "mean_overlap_with_original_route": float(np.mean([
            item["overlap_with_original_route"]
            for item in heldout_router_routes
        ])),
        "unique_expert_count_across_batch": len(heldout_expert_union),
        "expert_union": sorted(heldout_expert_union),
        "per_token_routes": heldout_router_routes,
    }

    heldout_batch_report = {
        "token_count_including_original": heldout_token_count,
        "heldout_token_count_excluding_original": heldout_token_count - 1,
        "activation_source": "one original vector plus eight independent seeded Gaussian vectors",
        "routing_policy": "fixed original selected expert IDs and fixed original router weights for the numerical comparison; a separate router-only pass measures the actual per-token top-k route changes",
        "selected_expert_ids": expert_ids,
        "router_variation": heldout_router_report,
        "signed_int4_metrics": output_metrics(heldout_reference, heldout_int4),
        "expert_local_rank32_hybrid_metrics": output_metrics(
            heldout_reference, heldout_local
        ),
        "expert_local_rank32_hybrid_storage_bytes": heldout_local_storage_bytes,
        "expert_local_rank32_hybrid_storage_ratio_vs_bf16": (
            sum(bank.numel() * 2 for bank in banks.values())
            / max(1, heldout_local_storage_bytes)
        ),
        "expert_local_rank32_hybrid_modes": heldout_local_modes,
        "per_token_metrics": heldout_per_token,
        "seconds": time.perf_counter() - heldout_started,
    }

    local_records = {
        "gate_proj": {
            "diagnostic_base": gate_local_base_records,
            "default_selector": gate_local_policy_records,
        },
        "up_proj": {
            "diagnostic_base": up_local_base_records,
            "default_selector": up_local_policy_records,
        },
        "down_proj": {
            "diagnostic_base": down_local_base_records,
            "default_selector": down_local_policy_records,
        },
    }
    local_base_storage_bytes = sum(
        item["storage_bytes"]
        for values in local_records.values()
        for item in values["diagnostic_base"]
    )
    local_policy_storage_bytes = sum(
        item["storage_bytes"]
        for values in local_records.values()
        for item in values["default_selector"]
    )
    local_policy_modes = {
        projection: sorted(set(
            item["mode"] for item in values["default_selector"]
        ))
        for projection, values in local_records.items()
    }

    projection_errors = {}
    for projection in ("gate_proj", "up_proj"):
        reference = banks[projection] @ activation
        projection_errors[projection] = {
            "signed_int4": output_metrics(reference, int4_outputs[projection]),
            "shared_expert_lattice_base_only": output_metrics(
                reference, lattice_outputs[projection]
            ),
            "default_quality_gated_selector": output_metrics(
                reference, lattice_policy_outputs[projection]
            ),
        }
    down_reference_projection = torch.stack([
        banks["down_proj"][i] @ hidden_ref[i] for i in range(top_k)
    ])
    projection_errors["gate_proj"]["expert_local_lattice_base_only"] = output_metrics(
        gate_ref, gate_local_base
    )
    projection_errors["gate_proj"]["expert_local_default_selector"] = output_metrics(
        gate_ref, gate_local_policy
    )
    projection_errors["up_proj"]["expert_local_lattice_base_only"] = output_metrics(
        up_ref, up_local_base
    )
    projection_errors["up_proj"]["expert_local_default_selector"] = output_metrics(
        up_ref, up_local_policy
    )
    projection_errors["down_proj"] = {
        "signed_int4_teacher_input": output_metrics(
            down_reference_projection, int4_outputs["down_proj"]
        ),
        "shared_expert_lattice_base_only_teacher_input": output_metrics(
            down_reference_projection, down_teacher_lattice
        ),
        "default_quality_gated_selector_teacher_input": output_metrics(
            down_reference_projection, down_policy_teacher
        ),
    }

    dense_bf16_bytes = sum(
        bank.numel() * 2 for bank in banks.values()
    )
    total_int4_bytes = sum(report["packed_storage_bytes"] for report in int4_reports.values())
    total_lattice_bytes = sum(
        report["total_storage_bytes"] for report in lattice_reports.values()
    )
    selected_policy_bytes = sum(
        report["default_selector"]["storage_bytes"]
        for report in lattice_reports.values()
    )
    selected_policy_modes = {
        projection: report["default_selector"]["mode"]
        for projection, report in lattice_reports.items()
    }
    report = {
        "repo_id": repo_id,
        "revision": revision,
        "layer": layer,
        "seed": seed,
        "activation_source": "synthetic seeded vector; actual model hidden state not loaded",
        "selected_expert_ids": expert_ids,
        "router_weights": route.tolist(),
        "router": {
            "tensor_name": router_name,
            "dtype": router_record["dtype"],
            "shape": router_record["shape"],
            "payload_bytes": router_record["payload_bytes"],
        },
        "selected_weight_payloads": {
            "tensor_count": len(tensor_records),
            "tensor_bytes": sum(record["payload_bytes"] for record in tensor_records),
            "mib": round(sum(record["payload_bytes"] for record in tensor_records) / 1024**2, 4),
            "unique_shard_headers": sorted(header_cache),
            "full_checkpoint_downloaded": False,
        },
        "projection_reference": "real checkpoint BF16 tensors converted to FP32",
        "projection_errors": projection_errors,
        "end_to_end_moe_block_errors": {
            "signed_int4": output_metrics(weighted_reference, weighted_int4),
            "expert_local_lattice_base_only_diagnostic": output_metrics(weighted_reference, weighted_local_base),
            "expert_local_default_quality_gated_selector": output_metrics(weighted_reference, weighted_local_policy),
            "shared_expert_lattice_base_only_diagnostic": output_metrics(weighted_reference, weighted_lattice),
            "default_quality_gated_selector": output_metrics(weighted_reference, weighted_policy),
        },
        "storage": {
            "dense_bf16_bytes_three_projections": dense_bf16_bytes,
            "signed_int4_total_bytes": total_int4_bytes,
            "signed_int4_ratio_vs_bf16": dense_bf16_bytes / max(1, total_int4_bytes),
            "diagnostic_shared_base_lattice_total_bytes": total_lattice_bytes,
            "diagnostic_shared_base_lattice_ratio_vs_bf16": dense_bf16_bytes / max(1, total_lattice_bytes),
            "default_quality_gated_selector_total_bytes": selected_policy_bytes,
            "default_quality_gated_selector_ratio_vs_bf16": dense_bf16_bytes / max(1, selected_policy_bytes),
            "default_quality_gated_selector_modes": selected_policy_modes,
            "expert_local_diagnostic_base_total_bytes": local_base_storage_bytes,
            "expert_local_diagnostic_base_ratio_vs_bf16": dense_bf16_bytes / max(1, local_base_storage_bytes),
            "expert_local_default_selector_total_bytes": local_policy_storage_bytes,
            "expert_local_default_selector_ratio_vs_bf16": dense_bf16_bytes / max(1, local_policy_storage_bytes),
            "expert_local_default_selector_modes": local_policy_modes,
            "expert_local_projection_records": local_records,
            "expert_local_rank_sweep": local_rank_sweep,
            "expert_local_rank32_default_selector": local_rank32_policy_report,
            "expert_local_rank32_heldout_batch": heldout_batch_report,
            "signed_int4_projection_details": int4_reports,
            "lattice_projection_details": lattice_reports,
        },
        "timings_seconds": {
            "dense_reference_forward": reference_seconds,
            "signed_int4_forward_and_pack": int4_seconds,
            "lattice_decomposition_and_forward": lattice_seconds,
            "expert_local_lattice_decomposition_and_forward": local_lattice_seconds,
            "expert_local_rank_sweep_seconds": local_rank_sweep_seconds,
            "note": "not a controlled performance benchmark; includes Python reference overhead",
        },
        "output_norms": {
            "reference": float(torch.linalg.vector_norm(weighted_reference).item()),
            "signed_int4": float(torch.linalg.vector_norm(weighted_int4).item()),
            "shared_expert_lattice_base_only_diagnostic": float(torch.linalg.vector_norm(weighted_lattice).item()),
            "default_quality_gated_selector": float(torch.linalg.vector_norm(weighted_policy).item()),
            "expert_local_lattice_base_only_diagnostic": float(torch.linalg.vector_norm(weighted_local_base).item()),
            "expert_local_default_quality_gated_selector": float(torch.linalg.vector_norm(weighted_local_policy).item()),
        },
        "scope": "one real Qwen3 sparse MoE layer; not a full transformer forward or generation",
        "matrixflow_formats": {
            "signed_int4": "existing grouped symmetric signed INT4 packer, range -7..7",
            "lattice": "existing 5D cross-expert shared-basis lattice with FP16 bases/cores",
            "lattice_residual_policy": "diagnostic base is measured separately; default quality/storage selector is also executed and reported",
            "expert_local_lattice": "independent per-expert row and column bases; same tile geometry and rank as shared-basis control",
        },
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261228)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        # Make existing MatrixFlow experiment modules importable.
        repo_root = Path(__file__).resolve().parents[2]
        sys.path.insert(0, str(repo_root / "experiments" / "moe_expert_v1"))
        report = run_matrixflow_comparison(
            repo_id=args.repo_id,
            revision=args.revision,
            layer=args.layer,
            seed=args.seed,
            rank=args.rank,
        )
    except (CheckpointMetadataError, RuntimeError, ValueError) as exc:
        print(f"MatrixFlow FP4/lattice comparison failed: {exc}", file=sys.stderr)
        return 2
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
