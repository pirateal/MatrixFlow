import unittest
import numpy as np
from six_axis_braid import make_cp_tensor
from adaptive_six_axis_residual import AdaptiveSixAxisWeights

class AdaptiveTests(unittest.TestCase):
    def test_activation_selection_prefers_high_impact_residual(self):
        shape=(4,4,3,3,2,2); w,_=make_cp_tensor(shape,rank=2,seed=4)
        rng=np.random.default_rng(9)
        x=rng.normal(size=(64,4,3,2)).astype(np.float32)
        x.reshape(64,-1)[:,0:4]*=8
        x.reshape(64,-1)[:,20:24]*=.05
        mat=np.zeros((24,24),dtype=np.float32)
        mat[0:4,0:4]+=.20; mat[0:4,20:24]+=.20
        w=w+mat.reshape((4,3,2,4,3,2)).transpose(0,3,1,4,2,5)
        a=AdaptiveSixAxisWeights.fit(w,x,1,(4,4),.25,50,2,"activation")
        m=AdaptiveSixAxisWeights.fit(w,x,1,(4,4),.25,50,2,"magnitude")
        xt=rng.normal(size=(64,4,3,2)).astype(np.float32)
        xt.reshape(64,-1)[:,0:4]*=8; xt.reshape(64,-1)[:,20:24]*=.05
        target=np.einsum('oiajbk,xijk->xoab',w,xt,optimize=True)
        ea=np.linalg.norm(a.project(xt)-target); em=np.linalg.norm(m.project(xt)-target)
        self.assertLessEqual(ea,em*1.05)

    def test_projection_matches_reconstructed_weight(self):
        w,_=make_cp_tensor((4,4,3,3,2,2),2,4)
        rng=np.random.default_rng(3); x=rng.normal(size=(5,4,3,2)).astype(np.float32)
        model=AdaptiveSixAxisWeights.fit(w,x,1,(4,4),1.0,50,3,"activation")
        expected=np.einsum('oiajbk,xijk->xoab',model.reconstruct(),x,optimize=True)
        np.testing.assert_allclose(model.project(x),expected,rtol=1e-5,atol=1e-5)

    def test_invalid_selection_rejected(self):
        w,_=make_cp_tensor(); x=np.ones((2,5,3,2),np.float32)
        with self.assertRaises(ValueError):
            AdaptiveSixAxisWeights.fit(w,x,2,selection="guess")

if __name__=="__main__": unittest.main()
