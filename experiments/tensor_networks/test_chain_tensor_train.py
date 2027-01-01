import itertools
import unittest

import numpy as np

from bench_mftn import make_chain
from chain_tensor_train import (
    compile_boolean_chain_to_tt,
    reconstruct_chain_truth_tensor,
    evaluate_chain_tt,
    count_chain_models_via_tt,
    count_tt_models,
    count_chain_models_dp,
)
from contraction_planner import execute_plan, greedy_plan
from mftn_compiler import compile_boolean_circuit, evaluate_boolean_circuit


def independent_chain_dp(net, expected):
    operations = {
        "AND": lambda a, b: a & b,
        "OR": lambda a, b: a | b,
        "XOR": lambda a, b: a ^ b,
        "NAND": lambda a, b: 1 ^ (a & b),
    }
    first = net["gates"][0]
    counts = [0, 0]
    for a in (0, 1):
        for b in (0, 1):
            counts[operations[first["op"]](a, b)] += 1
    for gate in net["gates"][1:]:
        next_counts = [0, 0]
        operation = operations[gate["op"]]
        for previous in (0, 1):
            for bit in (0, 1):
                next_counts[operation(previous, bit)] += counts[previous]
        counts = next_counts
    return counts[expected]


class DirectChainTTTests(unittest.TestCase):
    def test_direct_tt_matches_dense_mftn_and_scalar(self):
        for width in range(2, 9):
            net = make_chain(width)
            tt = compile_boolean_chain_to_tt(net)
            dense = execute_plan(
                compile_boolean_circuit(net),
                greedy_plan(compile_boolean_circuit(net)),
            )
            rebuilt = reconstruct_chain_truth_tensor(tt, width)
            self.assertEqual(rebuilt.shape, (2,) * (width + 1))
            expected_order = tuple(net["inputs"] + net["outputs"])
            permutation = [dense.indices.index(name) for name in expected_order]
            aligned_dense = np.transpose(dense.data, axes=permutation)
            np.testing.assert_array_equal(rebuilt, aligned_dense)
            for bits in itertools.product((0, 1), repeat=width):
                values = dict(zip(net["inputs"], bits))
                expected = evaluate_boolean_circuit(net, values)[net["outputs"][0]]
                self.assertEqual(int(rebuilt[bits + (expected,)]), 1)
                self.assertEqual(int(rebuilt[bits + (1 ^ expected,)]), 0)

    def test_direct_tt_has_bounded_chain_bonds(self):
        net = make_chain(16)
        tt = compile_boolean_chain_to_tt(net)
        self.assertEqual(tt.max_bond_dimension, 2)
        self.assertEqual(tt.discarded_frobenius_bound, 0.0)
        self.assertLess(tt.storage_elements, tt.dense_elements)

    def test_width_sixteen_tt_entry_evaluation(self):
        width = 16
        net = make_chain(width)
        tt = compile_boolean_chain_to_tt(net)
        rng = np.random.default_rng(20270101)
        for _ in range(128):
            bits = tuple(int(bit) for bit in rng.integers(0, 2, size=width))
            values = dict(zip(net["inputs"], bits))
            expected = evaluate_boolean_circuit(net, values)[net["outputs"][0]]
            self.assertEqual(evaluate_chain_tt(tt, bits, expected), 1)
            self.assertEqual(evaluate_chain_tt(tt, bits, 1 ^ expected), 0)

    def test_direct_tt_model_counts_match_generic_contraction(self):
        from model_counting import count_models
        for width in range(2, 17):
            net = make_chain(width)
            tt = compile_boolean_chain_to_tt(net)
            for expected in (0, 1):
                direct = count_chain_models_via_tt(net, expected)
                precompiled = count_tt_models(tt, expected)
                generic = count_models(
                    net, net["outputs"][0], expected_value=expected
                ).satisfying_assignments
                self.assertEqual(direct, precompiled)
                self.assertEqual(direct, generic)
                self.assertEqual(direct, count_chain_models_dp(net, expected))

    def test_arbitrary_precision_counts_beyond_int64(self):
        width = 128
        net = make_chain(width)
        true_count = count_chain_models_via_tt(net, 1)
        false_count = count_chain_models_via_tt(net, 0)
        self.assertEqual(true_count, independent_chain_dp(net, 1))
        self.assertEqual(false_count, independent_chain_dp(net, 0))
        self.assertEqual(true_count, count_chain_models_dp(net, 1))
        self.assertEqual(false_count, count_chain_models_dp(net, 0))
        self.assertEqual(true_count + false_count, 1 << width)
        self.assertGreater(true_count.bit_length(), 63)

    def test_non_chain_topology_rejected(self):
        net = {
            "inputs": ["a", "b", "c"],
            "outputs": ["z"],
            "gates": [
                {"op": "XOR", "inputs": ["a", "b"], "output": "x"},
                {"op": "AND", "inputs": ["c", "x"], "output": "z"},
            ],
        }
        with self.assertRaisesRegex(ValueError, "single-input-advance chain"):
            compile_boolean_chain_to_tt(net)


if __name__ == "__main__":
    unittest.main()
