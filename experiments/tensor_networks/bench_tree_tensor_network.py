"""Benchmark exact tree-TN model counting against brute force on small trees."""
from __future__ import annotations

import argparse
import itertools
import json
import random
import statistics
import time

from tree_tensor_network import compile_boolean_tree, count_tree_models, evaluate_tree


def make_balanced_tree(width: int, seed: int):
    rng = random.Random(seed)
    inputs = [f"i{i}" for i in range(width)]
    level = list(inputs)
    gates = []
    serial = 0
    ops = ("AND", "OR", "XOR", "NAND")
    while len(level) > 1:
        next_level = []
        for pos in range(0, len(level), 2):
            if pos + 1 == len(level):
                next_level.append(level[pos])
                continue
            output = f"w{serial}"
            serial += 1
            gates.append({
                "op": rng.choice(ops),
                "inputs": [level[pos], level[pos + 1]],
                "output": output,
            })
            next_level.append(output)
        level = next_level
    return {"inputs": inputs, "outputs": [level[0]], "gates": gates}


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
    parser.add_argument("--widths", nargs="+", type=int, default=[4, 8, 12, 16, 32, 64, 128, 256, 512, 1024])
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    rows = []
    for width in args.widths:
        if width < 2:
            raise SystemExit("width must be at least 2")
        net = make_balanced_tree(width, 20270101 + width)
        compile_ms, network = median_ms(lambda: compile_boolean_tree(net), args.repeats)
        count_ms, one_count = median_ms(lambda: count_tree_models(network, 1), args.repeats)
        zero_count = count_tree_models(network, 0)
        if zero_count + one_count != 1 << width:
            raise AssertionError("tree TN counts do not cover the full input space")
        scalar_ms = None
        if width <= 16:
            def brute_force():
                count = 0
                for bits in itertools.product((0, 1), repeat=width):
                    assignment = dict(zip(net["inputs"], bits))
                    count += evaluate_tree(network, assignment)
                return count
            scalar_ms, scalar_count = median_ms(brute_force, 1)
            if scalar_count != one_count:
                raise AssertionError("tree TN count differs from exhaustive scalar count")
        rows.append({
            "inputs": width,
            "gates": network.gate_count,
            "local_tensor_elements": network.local_tensor_elements,
            "models_output_1": one_count,
            "compile_median_ms": round(compile_ms, 6),
            "count_median_ms": round(count_ms, 6),
            "scalar_median_ms": None if scalar_ms is None else round(scalar_ms, 6),
        })
    print(json.dumps({"benchmark": "boolean_tree_tensor_network", "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
