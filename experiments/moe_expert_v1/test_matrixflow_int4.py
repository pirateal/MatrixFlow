"""Unit tests for MatrixFlow packed signed-INT4 weights."""
import unittest
import torch

from matrixflow_int4 import (
    dequantize,
    pack_signed_int4,
    packed_int4_linear,
    packed_int4_linear_groupwise,
    unpack_group,
)


class PackedInt4Tests(unittest.TestCase):
    def test_pack_decode_and_shape(self):
        weight = torch.tensor(
            [[-1.0, -0.5, 0.0, 0.5, 1.0, -0.25, 0.25, 0.75],
             [0.2, -0.3, 0.4, -0.5, 0.6, -0.7, 0.8, -0.9]],
            dtype=torch.float32,
        )
        packed = pack_signed_int4(weight, group_size=4)
        decoded = torch.cat(
            [unpack_group(packed.packed, i, 4) for i in range(2)], dim=1
        )
        self.assertEqual(decoded.dtype, torch.int8)
        self.assertTrue(torch.all(decoded >= -7))
        self.assertTrue(torch.all(decoded <= 7))
        self.assertEqual(tuple(packed.shape), tuple(weight.shape))
        self.assertEqual(tuple(dequantize(packed).shape), tuple(weight.shape))

    def test_streamed_matvec_matches_dequantized_reference(self):
        torch.manual_seed(7)
        weight = torch.randn(32, 64)
        inputs = torch.randn(64)
        packed = pack_signed_int4(weight, group_size=16)
        expected = torch.mv(dequantize(packed), inputs)
        actual = packed_int4_linear(inputs, packed, output_tile=8)
        self.assertTrue(torch.allclose(actual, expected, atol=2e-5, rtol=2e-5))

    def test_batched_output_shape(self):
        torch.manual_seed(11)
        weight = torch.randn(12, 32)
        inputs = torch.randn(5, 32)
        packed = pack_signed_int4(weight, group_size=8)
        actual = packed_int4_linear(inputs, packed, output_tile=4)
        self.assertEqual(tuple(actual.shape), (5, 12))

    def test_rejects_invalid_dimensions(self):
        with self.assertRaises(ValueError):
            pack_signed_int4(torch.randn(3, 7), group_size=4)
        with self.assertRaises(ValueError):
            pack_signed_int4(torch.randn(3, 8), group_size=3)

    def test_device_mismatch_rejected_when_cuda_available(self):
        if torch.cuda.is_available():
            packed = pack_signed_int4(torch.randn(4, 8))
            with self.assertRaises(ValueError):
                packed_int4_linear(torch.randn(8, device="cuda"), packed)


if __name__ == "__main__":
    unittest.main()
