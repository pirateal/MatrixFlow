"""Compare direct TT model counting with generic TN and scalar enumeration."""
from __future__ import annotations

import argparse
import itertools
import json
import statistics
import time

from bench_mftn import make_chain
from chain_tensor_train import (compile_boolean_chain_to_tt, count_chain_models_via_tt, count_tt_models, count_chain_models_dp)
from model_counting import count_models
from mftn_compiler import evaluate_boolean_circuit


def scalar_count(netlist: dict, output: str, expected: int) -> int:
    count = 0
    for bits in itertools.product((0, 1), repeat=len(netlist["inputs"])):
        values = dict(zip(netlist["inputs"], bits))
        count += evaluate_boolean_circuit(netlist, values)[output] == expected
    return count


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
    output = netlist["outputs"][0]
    train = compile_boolean_chain_to_tt(netlist)
    direct = count_tt_models(train, 1)
    generic_result = count_models(netlist, output, expected_value=1)
    scalar = scalar_count(netlist, output, 1)
    dp_result = count_chain_models_dp(netlist, 1)
    if direct != generic_result.satisfying_assignments or direct != scalar or direct != dp_result:
        raise AssertionError("TT, DP, generic TN and scalar counts differ")
    return {
        "input_width": width,
        "gate_count": len(netlist["gates"]),
        "satisfying_assignments": direct,
        "precompiled_tt_contract_median_ms": round(
            median_ms(lambda: count_tt_models(train, 1), repeats), 6
        ),
        "chain_dp_count_median_ms": round(
            median_ms(lambda: count_chain_models_dp(netlist, 1), repeats), 6
        ),
        "tt_compile_plus_count_median_ms": round(
            median_ms(lambda: count_chain_models_via_tt(netlist, 1), repeats), 6
        ),
        "generic_tensor_network_count_median_ms": round(
            median_ms(lambda: count_models(netlist, output, expected_value=1), repeats),
            6,
        ),
        "scalar_enumeration_median_ms": round(
            median_ms(lambda: scalar_count(netlist, output, 1), repeats), 6
        ),
        "generic_peak_intermediate_elements": generic_result.peak_intermediate_elements,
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
