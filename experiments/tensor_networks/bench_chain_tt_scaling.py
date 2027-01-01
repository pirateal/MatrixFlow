"""Scale direct TT chain model counting with arbitrary-precision counts."""
from __future__ import annotations

import argparse
import json
import statistics
import time

from bench_mftn import make_chain
from chain_tensor_train import (compile_boolean_chain_to_tt, count_chain_models_via_tt, count_tt_models, count_chain_models_dp)


def operation(op: str, left: int, right: int) -> int:
    if op == "AND":
        return left & right
    if op == "OR":
        return left | right
    if op == "XOR":
        return left ^ right
    if op == "NAND":
        return 1 ^ (left & right)
    raise ValueError(op)


def independent_dp(netlist: dict, expected: int) -> int:
    first = netlist["gates"][0]
    counts = [0, 0]
    for left in (0, 1):
        for right in (0, 1):
            counts[operation(first["op"], left, right)] += 1
    for gate in netlist["gates"][1:]:
        next_counts = [0, 0]
        for previous in (0, 1):
            for bit in (0, 1):
                next_counts[operation(gate["op"], previous, bit)] += counts[previous]
        counts = next_counts
    return counts[expected]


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
    tt = compile_boolean_chain_to_tt(netlist)
    true_count = count_tt_models(tt, 1)
    false_count = count_tt_models(tt, 0)
    if true_count != independent_dp(netlist, 1):
        raise AssertionError("TT true count differs from independent DP")
    if false_count != independent_dp(netlist, 0):
        raise AssertionError("TT false count differs from independent DP")
    if true_count != count_chain_models_dp(netlist, 1):
        raise AssertionError("TT true count differs from optimized chain DP")
    if false_count != count_chain_models_dp(netlist, 0):
        raise AssertionError("TT false count differs from optimized chain DP")
    if true_count + false_count != 1 << width:
        raise AssertionError("TT counts do not cover all input assignments")
    return {
        "input_width": width,
        "gate_count": len(netlist["gates"]),
        "dense_truth_tensor_elements": str(1 << (width + 1)),
        "tt_storage_elements": tt.storage_elements,
        "max_bond_dimension": tt.max_bond_dimension,
        "true_count_bits": true_count.bit_length(),
        "precompiled_tt_count_median_ms": round(
            median_ms(lambda: count_tt_models(tt, 1), repeats), 6
        ),
        "chain_dp_count_median_ms": round(
            median_ms(lambda: count_chain_models_dp(netlist, 1), repeats), 6
        ),
        "tt_compile_plus_count_median_ms": round(
            median_ms(lambda: count_chain_models_via_tt(netlist, 1), repeats), 6
        ),
        "independent_dp_count_median_ms": round(
            median_ms(lambda: independent_dp(netlist, 1), repeats), 6
        ),
        "exact_arbitrary_precision_match": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--widths", nargs="+", type=int, default=[16, 32, 64, 128, 256])
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps([run_case(width, args.repeats) for width in args.widths],
                     indent=2))


if __name__ == "__main__":
    main()
