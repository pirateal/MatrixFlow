"""Apply TT compression to actual dense MFTN Boolean circuit tensors."""
from __future__ import annotations

import argparse
import json
import statistics
import time

import numpy as np

from bench_mftn import make_chain
from contraction_planner import execute_plan, greedy_plan
from mftn_compiler import compile_boolean_circuit
from tensor_train import decompose, reconstruct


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
    tensors = compile_boolean_circuit(netlist)
    dense_tensor = execute_plan(tensors, greedy_plan(tensors)).data.astype(np.float64)
    train = decompose(dense_tensor, relative_cutoff=1e-12)
    rebuilt = reconstruct(train)
    error = float(np.linalg.norm(dense_tensor - rebuilt))
    if not np.allclose(rebuilt, dense_tensor, rtol=1e-10, atol=1e-10):
        raise AssertionError("TT did not preserve the MFTN truth tensor")
    if error > train.discarded_frobenius_bound + 1e-10:
        raise AssertionError("TT error exceeded its reported bound")
    return {
        "input_width": width,
        "gate_count": len(netlist["gates"]),
        "dense_truth_tensor_elements": int(dense_tensor.size),
        "tt_storage_elements": train.storage_elements,
        "storage_compression_ratio": round(
            dense_tensor.size / train.storage_elements, 3
        ),
        "max_bond_dimension": train.max_bond_dimension,
        "tt_decompose_median_ms": round(
            median_ms(lambda: decompose(dense_tensor, relative_cutoff=1e-12), repeats),
            6,
        ),
        "tt_reconstruct_median_ms": round(
            median_ms(lambda: reconstruct(train), repeats), 6
        ),
        "discarded_frobenius_bound": train.discarded_frobenius_bound,
        "actual_reconstruction_error": error,
        "exact_within_tolerance": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", nargs="+", type=int, default=[4, 6, 8, 10, 12])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps([run_case(width, args.repeats) for width in args.widths],
                     indent=2))


if __name__ == "__main__":
    main()
