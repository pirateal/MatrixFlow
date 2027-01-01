"""Compare tensor-contraction model counting with scalar assignment enumeration."""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import time

from bench_mftn import make_chain
from model_counting import count_models
from mftn_compiler import evaluate_boolean_circuit


def median_ms(fn, repeats: int) -> float:
    samples = []
    fn()
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(samples)


def scalar_count(netlist: dict, output: str, expected: int) -> int:
    count = 0
    for bits in itertools.product((0, 1), repeat=len(netlist["inputs"])):
        values = dict(zip(netlist["inputs"], bits))
        count += evaluate_boolean_circuit(netlist, values)[output] == expected
    return count


def run_case(width: int, repeats: int) -> dict:
    netlist = make_chain(width)
    output = netlist["outputs"][0]
    tensor_result = count_models(netlist, output, expected_value=1)
    scalar_result = scalar_count(netlist, output, 1)
    if tensor_result.satisfying_assignments != scalar_result:
        raise AssertionError("tensor model count differs from scalar enumeration")
    return {
        "input_width": width,
        "gate_count": len(netlist["gates"]),
        "satisfying_assignments": tensor_result.satisfying_assignments,
        "total_assignments": tensor_result.total_assignments,
        "tensor_count_median_ms": round(
            median_ms(lambda: count_models(netlist, output), repeats), 6
        ),
        "scalar_enumeration_median_ms": round(
            median_ms(lambda: scalar_count(netlist, output, 1), repeats), 6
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
