import unittest

import numpy as np

from mftn import Tensor, boolean_gate, contract


class BooleanTensorTests(unittest.TestCase):
    def test_and_truth_table(self):
        gate = boolean_gate("AND")
        for a in (0, 1):
            for b in (0, 1):
                self.assertEqual(int(gate.data[a, b, a & b]), 1)
                self.assertEqual(int(gate.data[a, b, 1 ^ (a & b)]), 0)

    def test_xor_truth_table(self):
        gate = boolean_gate("XOR")
        for a in (0, 1):
            for b in (0, 1):
                self.assertEqual(int(gate.data[a, b, a ^ b]), 1)

    def test_not_truth_table(self):
        gate = boolean_gate("NOT")
        self.assertEqual([int(gate.data[a, 1 ^ a]) for a in (0, 1)], [1, 1])

    def test_copy_tensor(self):
        gate = boolean_gate("COPY")
        for a in (0, 1):
            self.assertEqual(int(gate.data[a, a, a]), 1)
            self.assertEqual(int(gate.data[a, 1 ^ a, a]), 0)

    def test_pairwise_contraction(self):
        left = Tensor(np.array([[1, 2], [3, 4]]), ("x", "bond"))
        right = Tensor(np.array([[5, 6], [7, 8]]), ("bond", "y"))
        result = contract(left, right)
        self.assertEqual(result.indices, ("x", "y"))
        np.testing.assert_array_equal(result.data, np.array([[19, 22], [43, 50]]))

    def test_dimension_mismatch_rejected(self):
        left = Tensor(np.zeros((2, 3)), ("x", "bond"))
        right = Tensor(np.zeros((4, 2)), ("bond", "y"))
        with self.assertRaises(ValueError):
            contract(left, right)

    def test_repeated_local_index_rejected(self):
        with self.assertRaises(ValueError):
            Tensor(np.zeros((2, 2)), ("x", "x"))


if __name__ == "__main__":
    unittest.main()
