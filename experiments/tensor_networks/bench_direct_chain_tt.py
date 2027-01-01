"""Benchmark direct chain-to-TT compilation against dense MFTN contraction."""
from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

from bench_mftn import make_chain
from chain_tensor_train import compile_boolean_chain_to_tt, evaluate_chain_tt
from contraction_planner import execute_plan, greedy_plan
from mftn_compiler import compile_boolean_circuit, evaluate_boolean_circuit


def median_ms(fn, repeats: int) -> float:
    samples = []
    fn()
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return statistics.median(samples)


def run_case(width: int, repeats: int) -> dict:
    netlist = make_chain(width)

    def dense_pipeline():
        tensors = compile_boolean_circuit(netlist)
        return execute_plan(tensors, greedy_plan(tensors))

    dense = dense_pipeline()
    train = compile_boolean_chain_to_tt(netlist)
    rng = np.random.default_rng(20270101 + width)
    for _ in range(128):
        bits = tuple(int(bit) for bit in rng.integers(0, 2, size=width))
        expected = evaluate_boolean_circuit(
            netlist, dict(zip(netlist["inputs"], bits))
        )[netlist["outputs"][0]]
        if evaluate_chain_tt(train, bits, expected) != 1:
            raise AssertionError("direct TT rejected the correct output")
        if evaluate_chain_tt(train, bits, 1 ^ expected) != 0:
            raise AssertionError("direct TT accepted the incorrect output")

    return {
        "input_width": width,
        "gate_count": len(netlist["gates"]),
        "dense_truth_tensor_elements": int(dense.data.size),
        "direct_tt_storage_elements": train.storage_elements,
        "storage_compression_ratio": round(dense.data.size / train.storage_elements, 3),
        "max_bond_dimension": train.max_bond_dimension,
        "dense_pipeline_median_ms": round(median_ms(dense_pipeline, repeats), 6),
        "direct_tt_compile_median_ms": round(
            median_ms(lambda: compile_boolean_chain_to_tt(netlist), repeats), 6
        ),
        "dense_peak_intermediate_elements": greedy_plan(
            compile_boolean_circuit(netlist)
        ).peak_intermediate_elements,
        "direct_tt_sample_checks": 128,
        "exact_sample_equivalence": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", nargs="+", type=int, default=[4, 8, 12, 16, 20])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps([run_case(width, args.repeats) for width in args.widths],
                     indent=2))


if __name__ == "__main__":
    main()
