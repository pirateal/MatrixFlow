"""Benchmark exact CNF tensor contraction on structured low-width formulas."""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import time

from cnf_model_counting import count_cnf_models


def make_chain_cnf(width: int) -> list[list[int]]:
    if width < 3:
        raise ValueError("CNF chain requires at least three variables")
    clauses = []
    for i in range(width - 2):
        a, b, c = i + 1, i + 2, i + 3
        clauses.append([a, b, -c])
        clauses.append([-a, b, c])
    return clauses


def scalar_count(width: int, clauses: list[list[int]]) -> int:
    count = 0
    for values in itertools.product((0, 1), repeat=width):
        if all(any(
            values[abs(literal) - 1] == (1 if literal > 0 else 0)
            for literal in clause
        ) for clause in clauses):
            count += 1
    return count


def median_ms(fn, repeats: int) -> float:
    samples = []
    fn()
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(samples)


def run_case(width: int, repeats: int) -> dict:
    clauses = make_chain_cnf(width)
    tensor_result = count_cnf_models(width, clauses)
    scalar_result = scalar_count(width, clauses)
    if tensor_result.satisfying_assignments != scalar_result:
        raise AssertionError("CNF tensor count differs from brute force")
    return {
        "variable_count": width,
        "clause_count": len(clauses),
        "satisfying_assignments": tensor_result.satisfying_assignments,
        "total_assignments": tensor_result.total_assignments,
        "tensor_count_median_ms": round(
            median_ms(lambda: count_cnf_models(width, clauses), repeats), 6
        ),
        "scalar_enumeration_median_ms": round(
            median_ms(lambda: scalar_count(width, clauses), repeats), 6
        ),
        "peak_intermediate_elements_estimate": tensor_result.peak_intermediate_elements,
        "estimated_multiply_adds": tensor_result.estimated_multiply_adds,
        "exact_match": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", nargs="+", type=int, default=[4, 8, 12, 16])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps([run_case(width, args.repeats) for width in args.widths],
                     indent=2))


if __name__ == "__main__":
    main()
