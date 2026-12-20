import unittest
import torch

from fp4_gf16_lattice import (
    apply_symbol_lut, gf16_matvec, gf16_multiply_scalar,
    multiplication_table, pack_nibbles, unpack_nibbles, gf16_matvec_streaming,
)


class GF16LatticeTests(unittest.TestCase):
    def test_field_identity_and_zero(self):
        for a in range(16):
            self.assertEqual(gf16_multiply_scalar(a, 0), 0)
            self.assertEqual(gf16_multiply_scalar(a, 1), a)

    def test_multiplication_table_matches_scalar(self):
        table = multiplication_table()
        for a in range(16):
            for b in range(16):
                self.assertEqual(int(table[a, b]), gf16_multiply_scalar(a, b))

    def test_nonzero_elements_have_inverses(self):
        for a in range(1, 16):
            self.assertIn(1, [gf16_multiply_scalar(a, b) for b in range(1, 16)])

    def test_batched_matvec_matches_scalar_reference(self):
        weights = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.uint8)
        vectors = torch.tensor([[7, 8, 9], [10, 11, 12]], dtype=torch.uint8)
        actual = gf16_matvec(weights, vectors)
        expected = torch.zeros((2, 2), dtype=torch.uint8)
        for batch in range(2):
            for out in range(2):
                value = 0
                for k in range(3):
                    value ^= gf16_multiply_scalar(int(weights[out, k]), int(vectors[batch, k]))
                expected[batch, out] = value
        self.assertTrue(torch.equal(actual.cpu(), expected))

    def test_streaming_contraction_matches_full_product_reference(self):
        torch.manual_seed(9)
        weights = torch.randint(0, 16, (17, 31), dtype=torch.uint8)
        vectors = torch.randint(0, 16, (5, 31), dtype=torch.uint8)
        self.assertTrue(torch.equal(gf16_matvec(weights, vectors),
                                    gf16_matvec_streaming(weights, vectors)))

    def test_lut_activation(self):
        states = torch.tensor([0, 1, 2, 15], dtype=torch.uint8)
        lut = torch.tensor(list(reversed(range(16))), dtype=torch.uint8)
        self.assertEqual(apply_symbol_lut(states, lut).tolist(), [15, 14, 13, 0])

    def test_nibble_roundtrip(self):
        states = torch.tensor([0, 15, 3, 9, 12], dtype=torch.uint8)
        self.assertTrue(torch.equal(unpack_nibbles(pack_nibbles(states), 5), states))

    def test_reject_invalid_symbols(self):
        with self.assertRaises(ValueError):
            gf16_matvec(torch.tensor([[16]], dtype=torch.int16), torch.tensor([[1]]))
        with self.assertRaises(ValueError):
            gf16_multiply_scalar(2, 16)


if __name__ == "__main__":
    unittest.main()
