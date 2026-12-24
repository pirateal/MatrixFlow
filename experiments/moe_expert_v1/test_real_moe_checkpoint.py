import unittest
import numpy as np
from analyze_real_moe_checkpoint import balanced_three_factors,matrix_to_six_axis,six_axis_to_matrix,KEY_RE
from six_axis_braid import make_cp_tensor

class RealMoEShapeTests(unittest.TestCase):
    def test_factorization_products(self):
        for n in (1,2,3,384,768,1024,1536):
            f=balanced_three_factors(n); self.assertEqual(np.prod(f),n); self.assertEqual(tuple(sorted(f,reverse=True)),f)
    def test_factorization_maximizes_minimum_axis_for_384(self):
        factors = balanced_three_factors(384)
        self.assertEqual(np.prod(factors), 384)
        self.assertEqual(min(factors), 6)
        self.assertGreaterEqual(min(factors), 6)

    def test_matrix_roundtrip(self):
        for shape in ((768,384),(384,768),(64,32),(7,11)):
            w=np.arange(np.prod(shape),dtype=np.float32).reshape(shape); t,od,idims=matrix_to_six_axis(w)
            self.assertEqual(t.shape,(od[0],idims[0],od[1],idims[1],od[2],idims[2]))
            np.testing.assert_array_equal(six_axis_to_matrix(t),w)
    def test_six_axis_matrix_dimensions(self):
        t,_=make_cp_tensor((4,3,2,5,3,2),rank=2,seed=9)
        self.assertEqual(six_axis_to_matrix(t).shape,(24,30))
    def test_mixtral_expert_key_pattern(self):
        m=KEY_RE.search('model.layers.7.block_sparse_moe.experts.5.w2.weight')
        self.assertIsNotNone(m)
        self.assertEqual((int(m.group(1)),int(m.group(2)),m.group(3)),(7,5,'w2'))
    def test_reject_non_matrix(self):
        with self.assertRaises(ValueError): matrix_to_six_axis(np.zeros((2,3,4)))
if __name__=="__main__": unittest.main()
