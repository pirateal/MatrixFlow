import unittest
import torch
from quantization_aware_residual import quantization_aware_block_scores

class QuantizationAwareResidualTests(unittest.TestCase):
    def test_scores_measure_error_reduction_after_int4(self):
        torch.manual_seed(19)
        residual=torch.randn(2,8,16)
        x=torch.randn(20,16)
        scores=quantization_aware_block_scores(residual,x,4,4)
        self.assertEqual(tuple(scores.shape),(2,2,4))
        self.assertTrue(torch.isfinite(scores).all())
        # Directly verify one tile's score against the defining equation.
        from matrixflow_int4 import pack_signed_int4,dequantize
        b=residual[0,:4,:4]
        q=dequantize(pack_signed_int4(b,group_size=4))
        a=x[:,:4]@b.T
        rem=x[:,:4]@(b-q).T
        expected=(a.square().sum(1)-rem.square().sum(1)).mean()
        self.assertAlmostEqual(scores[0,0,0].item(),expected.item(),places=5)

    def test_expert_conditioned_weighted_inputs(self):
        r=torch.randn(2,4,8)
        x=torch.randn(2,5,8)
        w=torch.tensor([[1.,0.,0.,0.,0.],[0.,0.,0.,0.,1.]])
        s=quantization_aware_block_scores(r,x,2,4,w)
        self.assertEqual(tuple(s.shape),(2,2,2))
        self.assertTrue(torch.isfinite(s).all())

    def test_rejects_bad_inputs(self):
        r=torch.randn(1,4,8)
        with self.assertRaises(ValueError): quantization_aware_block_scores(r,torch.randn(3,7),2,4)
        with self.assertRaises(ValueError):
            quantization_aware_block_scores(r,torch.randn(3,8),2,4,torch.tensor([1.,-1.,1.]))

if __name__=="__main__": unittest.main()
