import unittest

import numpy as np

from zh_primitives import (fuse_spiders, h_box, hadamard, spider, z_spider_hadamard_conjugate)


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

    def test_pi_phase_z_spider_and_fusion(self):
        phased = spider("Z", ("a", "b", "bond"), phase=1)
        self.assertEqual(int(phased.data[1, 1, 1]), -1)
        left = spider("Z", ("a", "bond"), phase=1)
        right = spider("Z", ("bond", "b"), phase=1)
        fused = fuse_spiders(left, right, "bond", "Z", 1, 1)
        np.testing.assert_array_equal(fused.data, spider("Z", ("a", "b")).data)

    def test_pi_phase_x_spider_and_fusion(self):
        phased = spider("X", ("a", "b", "c"), phase=1)
        self.assertEqual(int(phased.data[1, 0, 0]), 1)
        self.assertEqual(int(phased.data[0, 0, 0]), 0)
        left = spider("X", ("a", "bond"), phase=0)
        right = spider("X", ("bond", "b"), phase=1)
        fused = fuse_spiders(left, right, "bond", "X", 0, 1)
        np.testing.assert_array_equal(fused.data, spider("X", ("a", "b"), 1).data)

    def test_zero_leg_pi_phase_spiders_are_zero(self):
        self.assertEqual(int(spider("Z", (), phase=1).data), 0)
        self.assertEqual(int(spider("X", (), phase=1).data), 0)

    def test_hadamard_color_change_for_zero_and_pi_phases(self):
        for rank in range(5):
            indices = tuple(f"q{i}" for i in range(rank))
            for phase in (0, 1):
                conjugated = z_spider_hadamard_conjugate(indices, phase)
                expected = 2 * spider("X", indices, phase).data
                np.testing.assert_array_equal(conjugated.data, expected)
                self.assertEqual(conjugated.indices, indices)

    def test_h_box_all_ones_exception(self):
        tensor = h_box(("a", "b", "c"))
        self.assertEqual(int(tensor.data[1, 1, 1]), -1)
        self.assertEqual(int(tensor.data[1, 1, 0]), 1)
        self.assertEqual(int(tensor.data[0, 0, 0]), 1)

    def test_rank_two_h_box_is_unnormalized_hadamard(self):
        box = h_box(("in", "out"))
        np.testing.assert_allclose(box.data / np.sqrt(2.0), hadamard().data)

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
