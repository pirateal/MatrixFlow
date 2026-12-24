import unittest
import numpy as np
from six_axis_braid import make_cp_tensor
from adaptive_six_axis_residual import AdaptiveSixAxisWeights

class DistributionShiftTests(unittest.TestCase):
    def test_multi_profile_calibration_improves_reversed_profile(self):
        rng=np.random.default_rng(77); shape=(8,8,6,6,4,4)
        w,_=make_cp_tensor(shape,3,77)
        outn=int(np.prod(shape[0::2])); inn=int(np.prod(shape[1::2]))
        r=np.zeros((outn,inn),np.float32)
        for _ in range(inn//6):
            rr=rng.integers(outn); cc=rng.integers(inn); r[rr,cc]+=rng.normal(scale=.22)
        w=w+r.reshape(tuple(shape[0::2])+tuple(shape[1::2])).transpose(0,3,1,4,2,5)
        sa=np.geomspace(3,.2,inn).astype(np.float32); sb=sa[::-1].copy()
        xa=rng.normal(size=(96,8,6,4)).astype(np.float32); xa.reshape(96,-1)[:]*=sa
        xb=rng.normal(size=(96,8,6,4)).astype(np.float32); xb.reshape(96,-1)[:]*=sb
        one=AdaptiveSixAxisWeights.fit(w,xa,2,(4,4),.2,50,17,"activation")
        both=AdaptiveSixAxisWeights.fit(w,np.concatenate([xa,xb]),2,(4,4),.2,50,17,"activation")
        xt=rng.normal(size=(96,8,6,4)).astype(np.float32); xt.reshape(96,-1)[:]*=sb
        target=np.einsum('oiajbk,xijk->xoab',w,xt,optimize=True)
        self.assertLess(np.linalg.norm(both.project(xt)-target),np.linalg.norm(one.project(xt)-target))
if __name__=="__main__": unittest.main()
