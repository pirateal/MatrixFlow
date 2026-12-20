"""Compare dense, activation-only, weight-energy and interaction selectors."""
from __future__ import annotations
import argparse
import json
import time
import torch

from adaptive_lattice import adaptive_lattice_matmul
from weight_aware_lattice import WeightAwareLattice
from interaction_lattice import InteractionLattice


def timed(fn, repeats):
    for _ in range(2):
        fn()
    start = time.perf_counter()
    for _ in range(repeats):
        value = fn()
    return value, (time.perf_counter() - start) * 1000 / repeats


def rel_l2(reference, value):
    return (torch.linalg.vector_norm(reference - value) /
            torch.linalg.vector_norm(reference).clamp_min(1e-12)).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--out", type=int, default=128)
    p.add_argument("--in-features", type=int, default=256)
    p.add_argument("--tile-in", type=int, default=16)
    p.add_argument("--active-fraction", type=float, default=0.25)
    p.add_argument("--sketch-dim", type=int, default=16)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args()
    torch.manual_seed(2026)
    w = torch.randn(args.out, args.in_features)
    x = torch.randn(args.batch, args.in_features)
    dense, dense_ms = timed(lambda: x @ w.T, args.repeats)
    activation, activation_ms = timed(
        lambda: adaptive_lattice_matmul(w, x, args.tile_in, args.active_fraction),
        args.repeats)
    weight_selector = WeightAwareLattice(w, args.tile_in)
    weighted, weighted_ms = timed(
        lambda: weight_selector(x, args.active_fraction), args.repeats)
    interaction_selector = InteractionLattice(w, args.tile_in, args.sketch_dim)
    interaction, interaction_ms = timed(
        lambda: interaction_selector(x, args.active_fraction), args.repeats)
    result = {
        "warning": "Synthetic CPU reference; timings include Python routing/gather overhead; no speed claim.",
        "shape": list(w.shape), "batch": args.batch, "tile_in": args.tile_in,
        "active_fraction": args.active_fraction, "sketch_dim": args.sketch_dim,
        "dense": {"ms": dense_ms, "relative_l2": 0.0},
        "activation_only": {"ms": activation_ms,
            "relative_l2": rel_l2(dense, activation.output),
            "mac_fraction": activation.mac_fraction},
        "weight_aware": {"ms": weighted_ms,
            "relative_l2": rel_l2(dense, weighted.output),
            "mac_fraction": weighted.mac_fraction},
        "interaction_aware": {"ms": interaction_ms,
            "relative_l2": rel_l2(dense, interaction.output),
            "mac_fraction": interaction.mac_fraction,
            "mean_sketch_residual_norm": interaction.sketch_residual_norm.mean().item()},
        "interaction_metadata_bytes": interaction_selector.projected_cells.numel() * 4,
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
