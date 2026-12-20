"""CUDA-only tests for MatrixFlow's packed INT4 RawKernel GEMV."""
import importlib.util
import unittest

import torch

from matrixflow_int4 import pack_signed_int4, packed_int4_linear_groupwise

CUDA_BACKEND = (
    torch.cuda.is_available()
    and importlib.util.find_spec("cupy") is not None
)

@unittest.skipUnless(CUDA_BACKEND, "requires PyTorch CUDA and CuPy")
class TestPackedInt4CudaGemv(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261220)

    def _check_dtype(self, input_dtype):
        from matrixflow_int4_cuda import packed_int4_gemv_cuda

        # Odd output count exercises the partial CTA at the end.
        out_features, in_features, group_size = 67, 256, 128
        weight = torch.randn(
            out_features, in_features, device="cuda", dtype=torch.float32
        ) * 0.1
        packed = pack_signed_int4(weight, group_size=group_size)
        inputs = torch.randn(
            in_features, device="cuda", dtype=input_dtype
        )

        candidate = packed_int4_gemv_cuda(inputs, packed)
        reference = packed_int4_linear_groupwise(inputs.float(), packed)

        self.assertEqual(tuple(candidate.shape), (out_features,))
        self.assertEqual(candidate.dtype, torch.float32)
        self.assertTrue(candidate.is_cuda)
        torch.testing.assert_close(
            candidate, reference, rtol=5e-4, atol=5e-4
        )

    def test_fp16_input_matches_torch_packed_reference(self):
        self._check_dtype(torch.float16)

    def test_fp32_input_matches_torch_packed_reference(self):
        self._check_dtype(torch.float32)


if __name__ == "__main__":
    unittest.main()
