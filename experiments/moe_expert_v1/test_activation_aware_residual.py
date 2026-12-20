import unittest
import torch
from activation_aware_residual import activation_block_scores, pack_activation_aware_residual
from matrixflow_moe_sparse_residual import pack_sparse_block_residual

class ActivationAwareResidualTests(unittest.TestCase):
    def test_activation_score_beats_raw_weight_norm(self):
        r = torch.zeros(1,4,8)
        r[0,:2,:4] = 10.0
        r[0,:2,4:] = 1.0
        x = torch.zeros(3,8); x[:,4:] = 1.0
        aware = pack_activation_aware_residual(r,x,2,4,0.25)
        norm, _ = pack_sparse_block_residual(r,2,4,0.25)
        self.assertEqual(aware.residual.coordinates[0].tolist(),[0,0,1])
        self.assertEqual(norm.coordinates[0].tolist(),[0,0,0])

    def test_expert_conditioned_and_weighted_calibration(self):
        r = torch.ones(2,4,8)
        x = torch.zeros(2,3,8); x[0,:,:4]=1; x[1,:,4:]=2
        w = torch.tensor([[1.,0.,0.],[0.,0.,1.]])
        s = activation_block_scores(r,x,2,4,w)
        self.assertGreater(s[0,0,0],s[0,0,1])
        self.assertGreater(s[1,0,1],s[1,0,0])

    def test_budget_and_score_capture(self):
        torch.manual_seed(4)
        r=torch.randn(2,8,16); x=torch.randn(12,16)
        result=pack_activation_aware_residual(r,x,4,4,0.25)
        self.assertEqual(result.residual.active_blocks,4)  # round(16 total blocks * 0.25 keep fraction)
        self.assertEqual(tuple(result.scores.shape),(2,2,4))
        self.assertGreaterEqual(result.selected_score_fraction,0.25)

    def test_invalid_calibration_rejected(self):
        r=torch.randn(1,4,8)
        with self.assertRaises(ValueError): activation_block_scores(r,torch.randn(3,7),2,4)
        with self.assertRaises(ValueError):
            activation_block_scores(r,torch.randn(3,8),2,4,torch.tensor([1.,-1.,1.]))

if __name__ == "__main__": unittest.main()
