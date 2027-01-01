"""Compare greedy and exhaustive contraction-order planning on graph families."""
from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

from contraction_planner import greedy_plan, optimal_plan
from mftn import Tensor


def make_network(family: str, size: int) -> list[Tensor]:
    if size < 3:
        raise ValueError("network size must be at least 3")
    if family == "chain":
        edges = [(i, i + 1) for i in range(size - 1)]
    elif family == "ring":
        edges = [(i, (i + 1) % size) for i in range(size)]
    elif family == "star":
        edges = [(0, i) for i in range(1, size)]
    else:
        raise ValueError(f"unknown graph family: {family}")

    incident = [[] for _ in range(size)]
    for edge_number, (left, right) in enumerate(edges):
        name = f"e{edge_number}"
        incident[left].append(name)
        incident[right].append(name)

    tensors = []
    for node in range(size):
        indices = (f"o{node}", *incident[node])
        data = np.ones((2,) * len(indices), dtype=np.int64)
        tensors.append(Tensor(data, indices))
    return tensors


def _median_ms(fn, repeats: int) -> float:
    samples = []
    fn()
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(samples)


def run_case(family: str, size: int, repeats: int) -> dict:
    tensors = make_network(family, size)
    greedy = greedy_plan(tensors)
    exact = optimal_plan(tensors, max_tensors=8)
    greedy_ms = _median_ms(lambda: greedy_plan(tensors), repeats)
    exact_ms = _median_ms(lambda: optimal_plan(tensors, max_tensors=8), repeats)
    return {
        "family": family,
        "tensor_count": size,
        "greedy_plan_ms": round(greedy_ms, 6),
        "exact_plan_ms": round(exact_ms, 6),
        "greedy_peak_elements": greedy.peak_intermediate_elements,
        "exact_peak_elements": exact.peak_intermediate_elements,
        "greedy_estimated_multiply_adds": greedy.estimated_multiply_adds,
        "exact_estimated_multiply_adds": exact.estimated_multiply_adds,
        "exact_lexicographic_objective_no_worse": (
            exact.peak_intermediate_elements,
            exact.estimated_multiply_adds,
        ) <= (
            greedy.peak_intermediate_elements,
            greedy.estimated_multiply_adds,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", type=int, default=[3, 4, 5, 6])
    parser.add_argument("--families", nargs="+", default=["chain", "ring", "star"])
    parser.add_argument("--repeats", type=int, default=1)
    args = parser.parse_args()
    results = [
        run_case(family, size, args.repeats)
        for family in args.families
        for size in args.sizes
        if size <= 8
    ]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
