import unittest
import numpy as np
from six_axis_braid import make_cp_tensor
from hybrid_six_axis_residual import HybridSixAxisWeights

class HybridTests(unittest.TestCase):
    def test_residual_improves_fit(self):
        w,_=make_cp_tensor((6,5,4,3,3,2),2,12)
        flat=w.reshape(72,30)
        for r,c in [(1,2),(9,11),(15,20)]:
            flat[r,c]+=1.8
        model=HybridSixAxisWeights.fit(w,1,(4,4),0.35,80,1)
        self.assertLess(np.linalg.norm(model.reconstruct()-w),
                        np.linalg.norm(model.base.reconstruct()-w))

    def test_projection_matches_reconstruction(self):
        w,_=make_cp_tensor((4,4,3,3,2,2),2,4)
        w.reshape(24,24)[2,3]+=0.7
        model=HybridSixAxisWeights.fit(w,1,(4,4),1.0,60,2)
        x=np.random.default_rng(4).normal(size=(2,4,3,2)).astype(np.float32)
        expected=np.einsum('oiajbk,xijk->xoab',model.reconstruct(),x,optimize=True)
        np.testing.assert_allclose(model.project(x),expected,rtol=1e-5,atol=1e-5)

    def test_quantizer_range_and_storage(self):
        w,_=make_cp_tensor((4,4,3,3,2,2),2)
        model=HybridSixAxisWeights.fit(w,1,keep_fraction=0.2,iterations=50)
        self.assertTrue(all(b.values.min()>=-8 and b.values.max()<=7 for b in model.blocks))
        self.assertGreater(model.storage_bytes,0)

    def test_bad_fraction(self):
        w,_=make_cp_tensor()
        with self.assertRaises(ValueError):
            HybridSixAxisWeights.fit(w,2,keep_fraction=0)

if __name__ == '__main__':
    unittest.main()
