import unittest

import numpy as np

from mftn import Tensor
from mftn_compiler import compile_boolean_network


class NetworkIRTests(unittest.TestCase):
    def test_compiled_network_tracks_open_and_bond_indices(self):
        net = {
            "inputs": ["a", "b"],
            "outputs": ["z"],
            "gates": [
                {"op": "XOR", "inputs": ["a", "b"], "output": "x"},
                {"op": "NOT", "inputs": ["x"], "output": "z"},
            ],
        }
        network = compile_boolean_network(net)
        self.assertEqual(network.open_indices, ("a", "b", "z"))
        self.assertEqual(network.bond_indices, ("x",))
        self.assertEqual(network.dimensions, {"a": 2, "b": 2, "x": 2, "z": 2})

    def test_copy_nodes_produce_pairwise_bonds(self):
        net = {
            "inputs": ["a"],
            "outputs": ["z"],
            "gates": [
                {"op": "COPY", "inputs": ["a"], "outputs": ["a0", "a1"]},
                {"op": "XOR", "inputs": ["a0", "a1"], "output": "z"},
            ],
        }
        network = compile_boolean_network(net)
        self.assertEqual(set(network.open_indices), {"a", "z"})
        self.assertEqual(set(network.bond_indices), {"a0", "a1"})

    def test_undeclared_dangling_index_rejected(self):
        with self.assertRaisesRegex(ValueError, "open-index declaration mismatch"):
            from network_ir import TensorNetwork
            TensorNetwork((Tensor(np.ones(2), ("x",)),), ())

    def test_dimension_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "dimension mismatch"):
            from network_ir import TensorNetwork
            TensorNetwork((
                Tensor(np.ones(2), ("x",)),
                Tensor(np.ones(3), ("x",)),
            ), ())

    def test_hyperedge_rejected_without_spider(self):
        with self.assertRaisesRegex(ValueError, "explicit COPY/spider"):
            from network_ir import TensorNetwork
            TensorNetwork((
                Tensor(np.ones(2), ("x",)),
                Tensor(np.ones(2), ("x",)),
                Tensor(np.ones(2), ("x",)),
            ), ())


if __name__ == "__main__":
    unittest.main()
