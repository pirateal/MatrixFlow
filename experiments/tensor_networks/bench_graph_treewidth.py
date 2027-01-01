"""Measure induced-width growth on controlled complete-graph circuits."""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import time

from graph_families import make_pairwise_or_clique
from graph_inference import IntermediateLimitExceeded, count_boolean_network_models
from mftn_compiler import evaluate_boolean_circuit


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
    parser.add_argument("--widths", nargs="+", type=int, default=[3, 4, 5, 6, 7, 8, 10, 12, 13, 14])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    rows = []
    for width in args.widths:
        net = make_pairwise_or_clique(width)
        output = net["outputs"][0]
        try:
            elapsed, result = median_ms(
                lambda: count_boolean_network_models(net, {output: 1}),
                args.repeats,
            )
        except IntermediateLimitExceeded as exc:
            rows.append({
                "inputs": width,
                "gates": len(net["gates"]),
                "status": "resource_cap_exceeded",
                "blocked_variable": exc.variable,
                "estimated_intermediate_elements": exc.estimated_elements,
                "configured_limit": exc.limit,
            })
            continue
        if result.count != width + 1:
            raise AssertionError("complete-pair model count differs from closed form")
        scalar_ms = None
        if width <= 12:
            def brute_force():
                count = 0
                for bits in itertools.product((0, 1), repeat=width):
                    assignment = dict(zip(net["inputs"], bits))
                    count += evaluate_boolean_circuit(net, assignment)[output]
                return count
            scalar_ms, scalar_count = median_ms(brute_force, 1)
            if scalar_count != result.count:
                raise AssertionError("variable elimination differs from scalar oracle")
        rows.append({
            "inputs": width,
            "gates": len(net["gates"]),
            "induced_width": result.induced_width,
            "propagated_wires": result.propagated_wires,
            "peak_intermediate_elements": result.peak_intermediate_elements,
            "models_output_1": result.count,
            "inference_median_ms": round(elapsed, 6),
            "scalar_median_ms": None if scalar_ms is None else round(scalar_ms, 6),
        })
    print(json.dumps({"benchmark": "complete_graph_treewidth", "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
