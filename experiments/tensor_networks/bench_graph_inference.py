"""Benchmark exact variable elimination on reconvergent low-width circuits."""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import time

from graph_inference import count_boolean_network_models
from mftn_compiler import evaluate_boolean_circuit


def make_reconvergent_ladder(width: int):
    if width < 2:
        raise ValueError("width must be at least two")
    inputs = [f"i{i}" for i in range(width)]
    gates = []
    state = inputs[0]
    serial = 0
    for index, wire in enumerate(inputs[1:], start=1):
        state_left, state_right = f"s{serial}a", f"s{serial}b"
        input_left, input_right = f"i{serial}a", f"i{serial}b"
        left, right, output = f"g{serial}a", f"g{serial}b", f"w{serial}"
        serial += 1
        gates.extend([
            {"op": "COPY", "inputs": [state], "outputs": [state_left, state_right]},
            {"op": "COPY", "inputs": [wire], "outputs": [input_left, input_right]},
            {"op": "AND", "inputs": [state_left, input_left], "output": left},
            {"op": "XOR", "inputs": [state_right, input_right], "output": right},
            {"op": "OR", "inputs": [left, right], "output": output},
        ])
        state = output
    return {"inputs": inputs, "outputs": [state], "gates": gates}


def median_ms(fn, repeats):
    samples = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter_ns()
        result = fn()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(samples), result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", nargs="+", type=int, default=[4, 8, 12, 16, 24, 32, 64])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    rows = []
    for width in args.widths:
        net = make_reconvergent_ladder(width)
        one_ms, one = median_ms(
            lambda: count_boolean_network_models(net, {net["outputs"][0]: 1}),
            args.repeats,
        )
        zero = count_boolean_network_models(net, {net["outputs"][0]: 0})
        if one.count + zero.count != 1 << width:
            raise AssertionError("output-conditioned counts do not cover all inputs")

        scalar_ms = None
        if width <= 16:
            def brute_force():
                count = 0
                for bits in itertools.product((0, 1), repeat=width):
                    assignment = dict(zip(net["inputs"], bits))
                    count += evaluate_boolean_circuit(net, assignment)[net["outputs"][0]]
                return count
            scalar_ms, scalar_count = median_ms(brute_force, 1)
            if scalar_count != one.count:
                raise AssertionError("variable-elimination count differs from scalar oracle")

        rows.append({
            "inputs": width,
            "gates": len(net["gates"]),
            "models_output_1": one.count,
            "elimination_variables": len(one.elimination_order),
            "induced_width": one.induced_width,
            "propagated_wires": one.propagated_wires,
            "peak_intermediate_elements": one.peak_intermediate_elements,
            "total_table_elements": one.total_table_elements,
            "inference_median_ms": round(one_ms, 6),
            "scalar_median_ms": None if scalar_ms is None else round(scalar_ms, 6),
        })
    print(json.dumps({"benchmark": "reconvergent_graph_variable_elimination", "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
