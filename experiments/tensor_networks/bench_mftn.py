"""Small CPU benchmark for exact Boolean tensor-network contraction.

This is a reference experiment, not a claim of MatrixFlow hardware acceleration.
It separates compilation, greedy planning, planned contraction, and a direct
scalar truth-table evaluator. Keep widths modest: the explicit output tensor
has 2**(width + 1) elements.
"""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import time

from contraction_planner import execute_plan, greedy_plan
from mftn_compiler import compile_boolean_circuit, evaluate_boolean_circuit


def make_chain(width: int) -> dict:
    if width < 2:
        raise ValueError("width must be at least 2")
    inputs = [f"x{i}" for i in range(width)]
    gates = []
    previous = "w0"
    gates.append({"op": "XOR", "inputs": inputs[:2], "output": previous})
    ops = ("AND", "OR", "XOR", "NAND")
    for i in range(2, width):
        output = f"w{i-1}"
        gates.append({"op": ops[(i - 2) % len(ops)],
                      "inputs": [previous, inputs[i]], "output": output})
        previous = output
    return {"inputs": inputs, "outputs": [previous], "gates": gates}


def _median_ms(fn, repeats: int) -> float:
    samples = []
    fn()  # warm-up
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(samples)


def run_benchmark(width: int, repeats: int = 3) -> dict:
    netlist = make_chain(width)
    compile_ms = _median_ms(lambda: compile_boolean_circuit(netlist), repeats)
    tensors = compile_boolean_circuit(netlist)
    plan_ms = _median_ms(lambda: greedy_plan(tensors), repeats)
    plan = greedy_plan(tensors)
    contraction_ms = _median_ms(lambda: execute_plan(tensors, plan), repeats)
    result = execute_plan(tensors, plan)

    def scalar_table():
        return [
            evaluate_boolean_circuit(netlist, dict(zip(netlist["inputs"], bits)))
            for bits in itertools.product((0, 1), repeat=width)
        ]

    scalar_ms = _median_ms(scalar_table, repeats)
    scalar = scalar_table()

    # The output tensor is ordered by the primary input legs then output leg.
    if result.indices != tuple(netlist["inputs"] + netlist["outputs"]):
        permutation = [result.indices.index(name)
                       for name in netlist["inputs"] + netlist["outputs"]]
        import numpy as np
        aligned = np.transpose(result.data, axes=permutation)
    else:
        aligned = result.data

    for row, bits in enumerate(itertools.product((0, 1), repeat=width)):
        expected = scalar[row][netlist["outputs"][0]]
        if int(aligned[bits + (expected,)]) != 1:
            raise AssertionError(f"tensor/scalar mismatch for inputs {bits}")
        if int(aligned[bits + (1 ^ expected,)]) != 0:
            raise AssertionError(f"nonzero wrong output for inputs {bits}")

    return {
        "width": width,
        "gate_count": len(netlist["gates"]),
        "compile_median_ms": round(compile_ms, 6),
        "greedy_plan_median_ms": round(plan_ms, 6),
        "planned_contract_median_ms": round(contraction_ms, 6),
        "planned_end_to_end_median_ms": round(compile_ms + plan_ms + contraction_ms, 6),
        "scalar_truth_table_median_ms": round(scalar_ms, 6),
        "peak_intermediate_elements_estimate": plan.peak_intermediate_elements,
        "estimated_multiply_adds": plan.estimated_multiply_adds,
        "output_tensor_elements": int(aligned.size),
        "exact_equivalence": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", nargs="+", type=int, default=[3, 4, 5, 6])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps([run_benchmark(w, args.repeats) for w in args.widths],
                     indent=2))


if __name__ == "__main__":
    main()
