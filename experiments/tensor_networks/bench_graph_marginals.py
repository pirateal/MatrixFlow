"""Benchmark joint output marginals against repeated conditioned inference."""
from __future__ import annotations

import argparse
import json
import statistics
import time

from bench_graph_inference import make_reconvergent_ladder
from graph_inference import count_boolean_network_models
from graph_marginals import count_boolean_network_output_distribution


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
        # Add a second independently exposed output from the first input.
        from mftn_compiler import compile_boolean_circuit
        # Existing ladder has a single output; append a NOT-derived output
        # from a copied branch so explicit fan-out semantics remain intact.
        net["gates"].extend([
            {"op": "COPY", "inputs": [net["inputs"][0]], "outputs": ["marg_a", "marg_b"]},
            {"op": "NOT", "inputs": ["marg_a"], "output": "out2"},
        ])
        net["outputs"].append("out2")
        joint_ms, joint = median_ms(lambda: count_boolean_network_output_distribution(net), args.repeats)

        def repeated():
            result = {}
            for a in (0, 1):
                for b in (0, 1):
                    result[(a, b)] = count_boolean_network_models(
                        net, {net["outputs"][0]: a, "out2": b}
                    ).count
            return result

        repeated_ms, repeated_counts = median_ms(repeated, args.repeats)
        if dict(joint.counts) != repeated_counts:
            raise AssertionError("joint output distribution differs from conditioned inference")
        rows.append({
            "inputs": width,
            "gates": len(net["gates"]),
            "output_patterns": len(joint.counts),
            "joint_median_ms": round(joint_ms, 6),
            "four_conditioned_runs_median_ms": round(repeated_ms, 6),
            "speed_ratio_repeated_over_joint": round(repeated_ms / joint_ms, 3) if joint_ms else None,
            "induced_width": joint.induced_width,
            "peak_intermediate_elements": joint.peak_intermediate_elements,
        })
    print(json.dumps({"benchmark": "joint_output_marginals", "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
