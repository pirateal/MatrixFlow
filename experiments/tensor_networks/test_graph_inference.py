import itertools
import unittest

import numpy as np

from graph_inference import (\n    _Factor, _factor_product, _factor_product_reference,\n    count_boolean_network_models,\n)
from mftn_compiler import evaluate_boolean_circuit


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
                self.assertEqual(len(result.elimination_order), 11)
                self.assertGreaterEqual(result.peak_intermediate_elements, 1)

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
