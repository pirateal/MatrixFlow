import unittest

import numpy as np

from zh_primitives import fuse_spiders, h_box, hadamard, spider


class ZHPrimitiveTests(unittest.TestCase):
    def test_z_spider_equality_tensor(self):
        tensor = spider("Z", ("a", "b", "c"))
        self.assertEqual(int(tensor.data[0, 0, 0]), 1)
        self.assertEqual(int(tensor.data[1, 1, 1]), 1)
        self.assertEqual(int(tensor.data[0, 1, 0]), 0)

    def test_x_spider_even_parity_tensor(self):
        tensor = spider("X", ("a", "b", "c"))
        self.assertEqual(int(tensor.data[0, 0, 0]), 1)
        self.assertEqual(int(tensor.data[1, 1, 0]), 1)
        self.assertEqual(int(tensor.data[1, 0, 0]), 0)

    def test_h_box_all_ones_exception(self):
        tensor = h_box(("a", "b", "c"))
        self.assertEqual(int(tensor.data[1, 1, 1]), -1)
        self.assertEqual(int(tensor.data[1, 1, 0]), 1)
        self.assertEqual(int(tensor.data[0, 0, 0]), 1)

    def test_hadamard_is_normalized_and_involutory(self):
        h = hadamard()
        np.testing.assert_allclose(h.data.T @ h.data, np.eye(2), atol=1e-15)
        np.testing.assert_allclose(h.data @ h.data, np.eye(2), atol=1e-15)

    def test_z_spider_fusion(self):
        left = spider("Z", ("a", "b", "bond"))
        right = spider("Z", ("bond", "c", "d"))
        fused = fuse_spiders(left, right, "bond", "Z")
        expected = spider("Z", ("a", "b", "c", "d"))
        np.testing.assert_array_equal(fused.data, expected.data)
        self.assertEqual(fused.indices, expected.indices)

    def test_x_spider_fusion(self):
        left = spider("X", ("a", "b", "bond"))
        right = spider("X", ("bond", "c", "d"))
        fused = fuse_spiders(left, right, "bond", "X")
        expected = spider("X", ("a", "b", "c", "d"))
        np.testing.assert_array_equal(fused.data, expected.data)

    def test_fusion_rejects_noncanonical_input(self):
        left = spider("Z", ("a", "bond"))
        right = spider("X", ("bond", "b", "c"))
        with self.assertRaises(ValueError):
            fuse_spiders(left, right, "bond", "Z")

    def test_fusion_requires_one_shared_leg(self):
        left = spider("Z", ("a", "bond0", "bond1"))
        right = spider("Z", ("bond0", "bond1", "b"))
        with self.assertRaises(ValueError):
            fuse_spiders(left, right, "bond0", "Z")


if __name__ == "__main__":
    unittest.main()
