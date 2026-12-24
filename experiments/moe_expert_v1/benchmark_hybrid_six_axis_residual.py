import argparse
import json
import statistics
import time
import numpy as np
from six_axis_braid import make_cp_tensor
from hybrid_six_axis_residual import HybridSixAxisWeights

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--shape',default='8,8,6,6,4,4')
    p.add_argument('--rank',type=int,default=2)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--keep-fraction',type=float,default=0.25)
    p.add_argument('--iterations',type=int,default=80)
    p.add_argument('--output',default='')
    a=p.parse_args()
    shape=tuple(map(int,a.shape.split(',')))
    if len(shape)!=6 or any(n<a.rank for n in shape):
        p.error('six dimensions required and every axis must be >= rank')
    w,_=make_cp_tensor(shape,3,27)
    rng=np.random.default_rng(28)
    flat=w.reshape(int(np.prod(shape[0::2])),int(np.prod(shape[1::2])))
    for _ in range(max(1,flat.size//500)):
        flat[rng.integers(flat.shape[0]),rng.integers(flat.shape[1])]+=rng.normal(scale=0.35)
    model=HybridSixAxisWeights.fit(w,a.rank,keep_fraction=a.keep_fraction,
                                   iterations=a.iterations,seed=29)
    x=rng.normal(size=(a.batch,shape[1],shape[3],shape[5])).astype(np.float32)
    dense=lambda:np.einsum('oiajbk,xijk->xoab',w,x,optimize=True)
    yd=dense()
    yh=model.project(x)
    times={'dense_ms':[],'hybrid_ms':[]}
    for _ in range(9):
        t=time.perf_counter();dense()
        times['dense_ms'].append((time.perf_counter()-t)*1e3)
        t=time.perf_counter();model.project(x)
        times['hybrid_ms'].append((time.perf_counter()-t)*1e3)
    report={
      'experiment':'Hybrid six-axis CP + sparse INT4 residual v0.1',
      'backend':'NumPy CPU FP32 reference',
      'shape':shape,'rank':a.rank,'batch':a.batch,'keep_fraction':a.keep_fraction,
      'dense_weight_bytes':model.dense_bytes,
      'hybrid_estimated_bytes':model.storage_bytes,
      'storage_fraction':model.storage_bytes/model.dense_bytes,
      'storage_ratio':model.dense_bytes/model.storage_bytes,
      'base_reconstruction_relative_error':model.base_error,
      'hybrid_reconstruction_relative_error':float(np.linalg.norm(model.reconstruct()-w)/(np.linalg.norm(w)+1e-30)),
      'projection_relative_error':float(np.linalg.norm(yh-yd)/(np.linalg.norm(yd)+1e-30)),
      'dense_median_ms':statistics.median(times['dense_ms']),
      'hybrid_median_ms':statistics.median(times['hybrid_ms']),
      'selected_blocks':len(model.blocks),'timings':times,
      'notes':'Synthetic CP-plus-sparse-perturbation workload. Storage estimate includes packed INT4 payload and per-block scale/coordinates, excludes allocator/object overhead and alignment. NumPy CPU reference only; no real model or CUDA validation.'
    }
    result=json.dumps(report,indent=2)
    print(result)
    if a.output:
        with open(a.output,'w') as f:f.write(result+'\n')

if __name__=='__main__':
    main()
