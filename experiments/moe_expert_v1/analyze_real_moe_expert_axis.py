"""Measure low-rank structure along the expert axis of real MoE weight banks.

For each projection, model W[e,:,:] = mean_W + sum_r A[e,r] * B[r,:,:].
This is deliberately different from shared row/column MCLP bases: it asks
whether experts are related as points in a low-dimensional expert subspace.
All reported activations/routes are seeded probes, not model traces.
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


def relative_error(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    return float((torch.linalg.vector_norm(reference - candidate) /
                  torch.linalg.vector_norm(reference).clamp_min(1e-12)).item())


def factor_expert_axis(bank: torch.Tensor, rank: int):
    """Return FP16 mean + expert coefficients + shared basis using a small Gram matrix."""
    experts = bank.shape[0]
    flat = bank.float().reshape(experts, -1)
    mean = flat.mean(dim=0)
    centered = flat - mean
    gram = centered @ centered.T
    values, vectors = torch.linalg.eigh((gram + gram.T) * 0.5)
    order = torch.argsort(values, descending=True)[:rank]
    singular = values[order].clamp_min(0).sqrt()
    u = vectors[:, order]
    basis = (u.T @ centered) / singular.clamp_min(1e-12).unsqueeze(1)
    coefficients = u * singular.unsqueeze(0)
    mean16 = mean.to(torch.float16)
    coeff16 = coefficients.to(torch.float16)
    basis16 = basis.to(torch.float16)
    reconstructed = mean16.float().unsqueeze(0) + coeff16.float() @ basis16.float()
    return reconstructed.reshape_as(bank), mean16, coeff16, basis16


def run(args):
    entries = discover_expert_keys(args.checkpoint)
    selected = sorted(
        [e for e in entries if e["layer"] == args.layer and e["projection"] == args.projection],
        key=lambda e: e["expert"],
    )[:args.max_experts]
    if len(selected) < 2:
        raise RuntimeError("expert-axis analysis requires at least two experts")
    with safe_open(args.checkpoint, framework="np") as handle:
        arrays = [np.asarray(handle.get_tensor(item["key"]), dtype=np.float32) for item in selected]
    if len({a.shape for a in arrays}) != 1:
        raise ValueError("expert projection shapes differ")
    bank = torch.from_numpy(np.stack(arrays))
    experts, out_features, in_features = bank.shape
    flat = bank.reshape(experts, -1)
    centered = flat - flat.mean(dim=0, keepdim=True)
    norms = torch.linalg.vector_norm(centered, dim=1).clamp_min(1e-12)
    similarity = torch.nn.functional.normalize(centered, dim=1) @ torch.nn.functional.normalize(centered, dim=1).T
    ranks = sorted(set([0, 1, 2, 4, 6, min(8, experts), experts]))
    cases = []
    rng = np.random.default_rng(args.seed)
    x = torch.from_numpy(rng.normal(size=(args.batch, in_features)).astype(np.float32))
    indices = torch.from_numpy(np.stack([
        rng.choice(experts, size=args.top_k, replace=False) for _ in range(args.batch)
    ]).astype(np.int64))
    route = torch.from_numpy(rng.random((args.batch, args.top_k)).astype(np.float32))
    route /= route.sum(dim=1, keepdim=True)
    dense_selected = bank[indices]
    dense_out = (torch.einsum("bi,bkoi->bko", x, dense_selected) * route.unsqueeze(-1)).sum(1)
    for rank in ranks:
        rank = min(rank, experts)
        start = time.perf_counter()
        if rank == 0:
            mean16 = bank.mean(dim=0).to(torch.float16)
            coeff16 = torch.empty((experts, 0), dtype=torch.float16)
            basis16 = torch.empty((0, out_features * in_features), dtype=torch.float16)
            reconstructed = mean16.float().unsqueeze(0).expand_as(bank)
        else:
            reconstructed, mean16, coeff16, basis16 = factor_expert_axis(bank, rank)
        fit_ms = (time.perf_counter() - start) * 1000
        storage = mean16.numel()*2 + coeff16.numel()*2 + basis16.numel()*2
        weight_error = relative_error(bank, reconstructed)
        routed = (torch.einsum("bi,bkoi->bko", x, reconstructed[indices]) * route.unsqueeze(-1)).sum(1)
        output_error = relative_error(dense_out, routed)
        dense_times, factor_times = [], []
        for _ in range(args.repeats):
            t0 = time.perf_counter()
            selected_w = bank[indices]
            _ = (torch.einsum("bi,bkoi->bko", x, selected_w) * route.unsqueeze(-1)).sum(1)
            dense_times.append((time.perf_counter()-t0)*1000)
            t0 = time.perf_counter()
            selected_w = reconstructed[indices]
            _ = (torch.einsum("bi,bkoi->bko", x, selected_w) * route.unsqueeze(-1)).sum(1)
            factor_times.append((time.perf_counter()-t0)*1000)
        cases.append({
            "rank": rank, "fit_ms": fit_ms, "storage_bytes": storage,
            "dense_fp16_bytes": bank.numel()*2,
            "storage_ratio_vs_fp16": bank.numel()*2/max(storage,1),
            "weight_relative_error": weight_error,
            "random_routed_output_relative_error": output_error,
            "dense_median_ms": statistics.median(dense_times),
            "reconstructed_dense_median_ms": statistics.median(factor_times),
        })
    return {
        "experiment": "Real TinyMoE expert-axis low-rank analysis",
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "layer": args.layer, "projection": args.projection,
        "expert_ids": [item["expert"] for item in selected],
        "shape_expert_out_in": list(bank.shape),
        "centered_expert_pairwise_cosine": similarity.tolist(),
        "centered_expert_norms": norms.tolist(),
        "rank_cases": cases,
        "activation_source": "seeded Gaussian probes; not model-captured hidden states",
        "routing_source": "seeded random top-k indices and normalized weights",
        "warning": "This is weight-space and synthetic routed-probe analysis, not task-quality validation or a fused kernel benchmark.",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--projection", choices=["w1", "w2", "w3"], default="w1")
    p.add_argument("--max-experts", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--top-k", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=20261224)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--output", default="real_tinymoe_expert_axis_report.json")
    a = p.parse_args()
    if a.max_experts < 2 or a.top_k < 1 or a.top_k > a.max_experts or a.threads < 1:
        p.error("invalid expert, top-k or thread count")
    torch.set_num_threads(a.threads)
    result = run(a)
    rendered = json.dumps(result, indent=2)
    print(rendered)
    Path(a.output).write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
