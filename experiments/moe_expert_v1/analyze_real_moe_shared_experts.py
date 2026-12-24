"""Test the 5D shared-expert MatrixFlow lattice on real TinyMoE weights.

All selected experts in one layer/projection share input/output bases; each
expert retains its own cell cores. Routing indices and activations are seeded
probes, not captured model-router decisions or hidden states.
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from analyze_real_moe_checkpoint import discover_expert_keys
from matrixflow_moe_lattice import (
    decompose_expert_bank,
    multi_expert_lattice_forward,
    multi_expert_storage_report,
)


def run(args):
    entries = discover_expert_keys(args.checkpoint)
    selected = sorted(
        [e for e in entries
         if e["layer"] == args.layer and e["projection"] == args.projection],
        key=lambda e: e["expert"],
    )[:args.max_experts]
    if len(selected) < 2:
        raise RuntimeError("Shared-expert experiment requires at least two experts")

    with safe_open(args.checkpoint, framework="np") as handle:
        arrays = [np.asarray(handle.get_tensor(item["key"]), dtype=np.float32)
                  for item in selected]
    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        raise ValueError(f"Expert weight shapes differ: {shapes}")
    bank = torch.from_numpy(np.stack(arrays, axis=0))
    experts, out_features, in_features = bank.shape

    fit_start = time.perf_counter()
    lattice = decompose_expert_bank(
        bank,
        tile_out=args.tile_out,
        tile_in=args.tile_in,
        rank_out=args.rank_out,
        rank_in=args.rank_in,
        alternating_passes=args.passes,
        residual_group_size=args.group_size,
        base_only_tolerance=args.base_tolerance,
        max_storage_fraction_of_fp16=args.max_fp16_fraction,
    )
    fit_ms = (time.perf_counter() - fit_start) * 1000.0

    rng = np.random.default_rng(args.seed)
    x = torch.from_numpy(
        rng.normal(size=(args.batch, in_features)).astype(np.float32)
    )
    indices_np = np.stack([
        rng.choice(experts, size=args.top_k, replace=False)
        for _ in range(args.batch)
    ])
    indices = torch.from_numpy(indices_np.astype(np.int64))
    routing = torch.from_numpy(
        rng.random(size=(args.batch, args.top_k)).astype(np.float32)
    )
    routing = routing / routing.sum(dim=1, keepdim=True)

    selected_weights = bank[indices]
    dense_selected = torch.einsum("bi,bkoi->bko", x, selected_weights)
    dense_output = (dense_selected * routing.unsqueeze(-1)).sum(dim=1)
    lattice_output = multi_expert_lattice_forward(
        x, indices, lattice, routing_weights=routing
    )
    output_error = float(
        (torch.linalg.vector_norm(lattice_output - dense_output) /
         torch.linalg.vector_norm(dense_output).clamp_min(1e-12)).item()
    )

    dense_times, lattice_times = [], []
    for _ in range(args.repeats):
        start = time.perf_counter()
        selected_weights = bank[indices]
        dense_selected = torch.einsum("bi,bkoi->bko", x, selected_weights)
        (dense_selected * routing.unsqueeze(-1)).sum(dim=1)
        dense_times.append((time.perf_counter() - start) * 1000.0)
        start = time.perf_counter()
        multi_expert_lattice_forward(x, indices, lattice, routing_weights=routing)
        lattice_times.append((time.perf_counter() - start) * 1000.0)

    return {
        "experiment": "Real TinyMoE 5D shared-expert lattice CPU analysis",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "layer": args.layer,
        "projection": args.projection,
        "expert_ids": [item["expert"] for item in selected],
        "device": "CPU",
        "weight_shape_expert_out_in": list(bank.shape),
        "fit_time_ms": fit_ms,
        "storage": multi_expert_storage_report(lattice),
        "random_routed_output_relative_error": output_error,
        "routing_source": "seeded random top-k expert indices and normalized weights",
        "activation_source": "seeded Gaussian probes; not model-captured hidden states",
        "top_k": args.top_k,
        "batch": args.batch,
        "dense_median_ms": statistics.median(dense_times),
        "lattice_median_ms": statistics.median(lattice_times),
        "warning": (
            "Real pretrained expert weights are analysed, but inputs and routes "
            "are synthetic probes. This is not task-quality validation or an "
            "optimized CPU/CUDA kernel benchmark."
        ),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--projection", choices=["w1", "w2", "w3"], default="w1")
    p.add_argument("--max-experts", type=int, default=8)
    p.add_argument("--tile-out", type=int, default=64)
    p.add_argument("--tile-in", type=int, default=128)
    p.add_argument("--rank-out", type=int, default=8)
    p.add_argument("--rank-in", type=int, default=8)
    p.add_argument("--passes", type=int, default=2)
    p.add_argument("--group-size", type=int, default=128)
    p.add_argument("--base-tolerance", type=float, default=0.01)
    p.add_argument("--max-fp16-fraction", type=float, default=0.75)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--seed", type=int, default=20261224)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--output", default="real_tinymoe_shared_expert_report.json")
    a = p.parse_args()
    if a.max_experts < 2 or a.top_k < 1 or a.top_k > a.max_experts or a.threads < 1:
        p.error("invalid expert, top-k or thread count")
    torch.set_num_threads(a.threads)
    report = run(a)
    rendered = json.dumps(report, indent=2)
    print(rendered)
    Path(a.output).write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
