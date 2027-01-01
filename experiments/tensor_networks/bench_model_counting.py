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


def make_balanced_tree(width: int) -> dict:
    if width < 2 or width & (width - 1):
        raise ValueError("balanced tree width must be a power of two")
    inputs = [f"x{i}" for i in range(width)]
    current = list(inputs)
    gates = []
    ops = ("XOR", "AND", "OR", "NAND")
    number = 0
    while len(current) > 1:
        next_level = []
        for position in range(0, len(current), 2):
            output = f"tree{number}"
            gates.append({
                "op": ops[number % len(ops)],
                "inputs": current[position:position + 2],
                "output": output,
            })
            next_level.append(output)
            number += 1
        current = next_level
    return {"inputs": inputs, "outputs": current, "gates": gates}


def run_case(width: int, repeats: int, family: str) -> dict:
    netlist = make_chain(width) if family == "chain" else make_balanced_tree(width)
    output = netlist["outputs"][0]
    tensor_result = count_models(netlist, output, expected_value=1)
    scalar_result = scalar_count(netlist, output, 1)
    if tensor_result.satisfying_assignments != scalar_result:
        raise AssertionError("tensor model count differs from scalar enumeration")
    return {
        "family": family,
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
    parser.add_argument("--families", nargs="+", default=["chain", "balanced-tree"])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    cases = [
        run_case(width, args.repeats, family)
        for family in args.families
        for width in args.widths
        if family != "balanced-tree" or (width >= 2 and not (width & (width - 1)))
    ]
    print(json.dumps(cases, indent=2))


if __name__ == "__main__":
    main()
