import json
import numpy as np
from six_axis_braid import make_cp_tensor
from adaptive_six_axis_residual import AdaptiveSixAxisWeights

def run():
    rng=np.random.default_rng(77); shape=(8,8,6,6,4,4)
    w,_=make_cp_tensor(shape,3,77)
    outn=int(np.prod(shape[0::2])); inn=int(np.prod(shape[1::2]))
    residual=np.zeros((outn,inn),np.float32)
    for _ in range(inn//6):
        rr=rng.integers(outn); cc=rng.integers(inn); residual[rr,cc]+=rng.normal(scale=.22)
    w=w+residual.reshape(tuple(shape[0::2])+tuple(shape[1::2])).transpose(0,3,1,4,2,5)
    scale_a=np.geomspace(3.0,.2,inn).astype(np.float32); scale_b=scale_a[::-1].copy()
    xa=rng.normal(size=(96,8,6,4)).astype(np.float32); xa.reshape(96,-1)[:]*=scale_a
    xb=rng.normal(size=(96,8,6,4)).astype(np.float32); xb.reshape(96,-1)[:]*=scale_b
    single=AdaptiveSixAxisWeights.fit(w,xa,2,(4,4),.2,50,17,"activation")
    multi=AdaptiveSixAxisWeights.fit(w,np.concatenate([xa,xb]),2,(4,4),.2,50,17,"activation")
    magnitude=AdaptiveSixAxisWeights.fit(w,xa,2,(4,4),.2,50,17,"magnitude")
    scores={}
    for profile,scale in [("matched_A",scale_a),("reversed_B",scale_b),("uniform",np.ones(inn,np.float32))]:
        xt=rng.normal(size=(96,8,6,4)).astype(np.float32); xt.reshape(96,-1)[:]*=scale
        target=np.einsum('oiajbk,xijk->xoab',w,xt,optimize=True); scores[profile]={}
        for name,model in [("single_profile_activation",single),("multi_profile_activation",multi),("weight_magnitude",magnitude)]:
            scores[profile][name]=float(np.linalg.norm(model.project(xt)-target)/(np.linalg.norm(target)+1e-30))
    return {"experiment":"Multi-profile activation calibration under distribution shift","shape":shape,"rank":2,"block_shape":[4,4],"residual_budget":.2,"calibration_batches":{"single_profile":96,"multi_profile":192},"relative_projection_errors":scores,"notes":"Synthetic CP background plus sparse residuals. Multi-profile calibration concatenates 96 samples from each of two opposing channel-energy profiles. Held-out evaluation uses matched, reversed and uniform profiles. Distribution-specific synthetic result, not a pretrained-model claim."}
if __name__=="__main__":
    result=run(); print(json.dumps(result,indent=2))
    with open("activation_distribution_shift.json","w") as f: json.dump(result,f,indent=2)
