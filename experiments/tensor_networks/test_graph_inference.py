import itertools
import unittest

import numpy as np

from graph_inference import (
    IntermediateLimitExceeded, _Factor, _build_primal_adjacency,
    _eliminate_from_adjacency, _factor_product, _factor_product_reference,
    _min_fill_variable, count_boolean_network_models,
)
from mftn_compiler import evaluate_boolean_circuit
from graph_families import make_pairwise_or_clique


def reconvergent_netlist():
    return {
        "inputs": ["a", "b", "c"],
        "outputs": ["z", "q"],
        "gates": [
            {"op": "COPY", "inputs": ["a"], "outputs": ["a0", "a1"]},
            {"op": "COPY", "inputs": ["c"], "outputs": ["c0", "c1"]},
            {"op": "XOR", "inputs": ["a0", "b"], "output": "x"},
            {"op": "AND", "inputs": ["a1", "c0"], "output": "y"},
            {"op": "COPY", "inputs": ["x"], "outputs": ["x0", "x1"]},
            {"op": "OR", "inputs": ["x0", "y"], "output": "z"},
            {"op": "XOR", "inputs": ["x1", "c1"], "output": "q"},
        ],
    }


class GraphInferenceTests(unittest.TestCase):
    def test_einsum_factor_product_matches_indexed_oracle(self):
        factors = [
            _Factor(("a", "b"), np.array([[1, 0], [0, 1]], dtype=object)),
            _Factor(("c", "b"), __import__("numpy").array([[0, 1], [1, 0]], dtype=object)),
            _Factor(("a", "d", "c"), np.arange(8, dtype=object).reshape(2, 2, 2)),
            _Factor((), np.asarray(3, dtype=object)),
        ]
        fast = _factor_product(factors)
        reference = _factor_product_reference(factors)
        self.assertEqual(fast.variables, reference.variables)
        np.testing.assert_array_equal(fast.values, reference.values)

    def test_incremental_min_fill_graph_matches_rebuild_oracle(self):
        factors = [
            _Factor(("a", "b"), np.ones((2, 2), dtype=np.uint8)),
            _Factor(("b", "c"), np.ones((2, 2), dtype=np.uint8)),
            _Factor(("c", "d"), np.ones((2, 2), dtype=np.uint8)),
            _Factor(("d", "a"), np.ones((2, 2), dtype=np.uint8)),
            _Factor(("b", "e"), np.ones((2, 2), dtype=np.uint8)),
        ]
        remaining = {"a", "b", "c", "d", "e"}
        adjacency = _build_primal_adjacency(factors, remaining)
        while remaining:
            variable = _min_fill_variable(adjacency, remaining)
            selected = [factor for factor in factors if variable in factor.variables]
            union = []
            for factor in selected:
                for name in factor.variables:
                    if name not in union:
                        union.append(name)
            output_scope = tuple(name for name in union if name != variable)
            factors = [factor for factor in factors if variable not in factor.variables]
            if output_scope:
                factors.append(_Factor(
                    output_scope, np.ones((2,) * len(output_scope), dtype=np.uint8)
                ))
            remaining.remove(variable)
            _eliminate_from_adjacency(adjacency, variable, remaining)
            rebuilt = _build_primal_adjacency(factors, remaining)
            self.assertEqual(
                {name: adjacency[name] & remaining for name in remaining},
                rebuilt,
            )

    def test_reconvergent_network_matches_all_output_assignments(self):
        net = reconvergent_netlist()
        reference = { (z, q): 0 for z in (0, 1) for q in (0, 1) }
        for bits in itertools.product((0, 1), repeat=3):
            outputs = evaluate_boolean_circuit(net, dict(zip(net["inputs"], bits)))
            reference[(outputs["z"], outputs["q"])] += 1

        for z in (0, 1):
            for q in (0, 1):
                result = count_boolean_network_models(net, {"z": z, "q": q})
                self.assertEqual(result.count, reference[(z, q)])
                self.assertEqual(len(result.elimination_order) + result.propagated_wires, 11)
                self.assertGreaterEqual(result.induced_width, 0)
                self.assertGreaterEqual(result.peak_intermediate_elements, 1)
                if result.steps:
                    self.assertGreaterEqual(
                        result.peak_intermediate_elements,
                        1 << (result.induced_width + 1),
                    )

    def test_single_output_condition_matches_scalar_enumeration(self):
        net = reconvergent_netlist()
        for z in (0, 1):
            expected = 0
            for bits in itertools.product((0, 1), repeat=3):
                outputs = evaluate_boolean_circuit(net, dict(zip(net["inputs"], bits)))
                expected += outputs["z"] == z
            got = count_boolean_network_models(net, {"z": z})
            self.assertEqual(got.count, expected)

    def test_unfixed_outputs_are_marginalized(self):
        net = reconvergent_netlist()
        result = count_boolean_network_models(net)
        self.assertEqual(result.count, 8)

    def test_complete_pair_graph_matches_closed_form_and_brute_force(self):
        for width in range(3, 7):
            net = make_pairwise_or_clique(width)
            result_one = count_boolean_network_models(net, {net["outputs"][0]: 1})
            result_zero = count_boolean_network_models(net, {net["outputs"][0]: 0})
            self.assertEqual(result_one.count, width + 1)
            self.assertEqual(result_zero.count, (1 << width) - width - 1)
            self.assertEqual(result_one.count + result_zero.count, 1 << width)
            self.assertGreater(result_one.propagated_wires, 0)
            self.assertGreaterEqual(result_one.induced_width, 0)
            brute = 0
            for bits in itertools.product((0, 1), repeat=width):
                outputs = evaluate_boolean_circuit(net, dict(zip(net["inputs"], bits)))
                brute += outputs[net["outputs"][0]]
            self.assertEqual(result_one.count, brute)
        self.assertGreater(
            count_boolean_network_models(
                make_pairwise_or_clique(6), {"all13": 1}
            ).induced_width,
            3,
        )

    def test_high_treewidth_contraction_respects_memory_guard(self):
        net = make_pairwise_or_clique(6)
        with self.assertRaises(IntermediateLimitExceeded) as caught:
            count_boolean_network_models(
                net, {net["outputs"][0]: 1}, max_intermediate_elements=16
            )
        self.assertGreater(caught.exception.estimated_elements, 16)
        self.assertTrue(caught.exception.variable)

    def test_unconstrained_primary_input_contributes_factor_two(self):
        net = {
            "inputs": ["a", "b", "unused"],
            "outputs": ["z"],
            "gates": [
                {"op": "XOR", "inputs": ["a", "b"], "output": "z"},
            ],
        }
        self.assertEqual(count_boolean_network_models(net, {"z": 0}).count, 4)
        self.assertEqual(count_boolean_network_models(net, {"z": 1}).count, 4)

    def test_uint64_and_arbitrary_precision_boundaries_are_exact(self):
        for width in (63, 64):
            inputs = [f"i{i}" for i in range(width)]
            net = {
                "inputs": inputs,
                "outputs": ["z"],
                "gates": [
                    {"op": "NOT", "inputs": [inputs[0]], "output": "z"},
                ],
            }
            got = count_boolean_network_models(net, {"z": 1})
            self.assertEqual(got.count, 1 << (width - 1))

    def test_invalid_output_condition_rejected(self):
        net = reconvergent_netlist()
        with self.assertRaises(ValueError):
            count_boolean_network_models(net, {"missing": 1})
        with self.assertRaises(ValueError):
            count_boolean_network_models(net, {"z": 2})


if __name__ == "__main__":
    unittest.main()
