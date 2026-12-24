import argparse, json, statistics, time
import numpy as np
from six_axis_braid import SixAxisCPWeights, make_cp_tensor

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--shape',default='8,8,6,6,4,4')
    p.add_argument('--rank',type=int,default=3)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--iterations',type=int,default=80)
    p.add_argument('--warmup',type=int,default=2)
    p.add_argument('--repeats',type=int,default=7)
    p.add_argument('--output',default='')
    a=p.parse_args(); shape=tuple(map(int,a.shape.split(',')))
    if len(shape)!=6 or any(n<a.rank for n in shape): p.error('six dimensions required; each >= rank')
    w,_=make_cp_tensor(shape,a.rank,seed=19)
    model=SixAxisCPWeights.fit(w,a.rank,a.iterations,seed=19)
    rng=np.random.default_rng(20); x=rng.normal(size=(a.batch,shape[1],shape[3],shape[5])).astype(np.float32)
    dense=lambda: np.einsum('oiajbk,xijk->xoab',w,x,optimize=True)
    yd=dense(); yl=model.project(x)
    times={'dense_ms':[],'six_axis_ms':[]}
    for i in range(a.warmup+a.repeats):
        t=time.perf_counter(); dense(); td=(time.perf_counter()-t)*1000
        t=time.perf_counter(); model.project(x); tl=(time.perf_counter()-t)*1000
        if i>=a.warmup: times['dense_ms'].append(td); times['six_axis_ms'].append(tl)
    random_w=rng.normal(size=shape).astype(np.float32)
    random_model=SixAxisCPWeights.fit(random_w,a.rank,max(25,a.iterations//2),seed=21)
    report={'experiment':'Six-Axis Cross-Braid CP Lattice v0.1','backend':'NumPy CPU FP32','shape':shape,'rank':a.rank,'batch':a.batch,
      'dense_weight_bytes':model.dense_bytes,'cp_factor_bytes':model.storage_bytes,'storage_fraction':model.storage_bytes/model.dense_bytes,
      'storage_reduction':model.dense_bytes/model.storage_bytes,'fit_relative_l2_error':model.fit_error,
      'projection_relative_l2_error':float(np.linalg.norm(yl-yd)/(np.linalg.norm(yd)+1e-30)),
      'random_control_relative_l2_error':random_model.fit_error,
      'dense_median_ms':statistics.median(times['dense_ms']),'six_axis_median_ms':statistics.median(times['six_axis_ms']),
      'timings':times,'notes':'Synthetic CP-generated tensor. CPU NumPy reference only; timing is host-specific. No speedup or real-model quality claim.'}
    s=json.dumps(report,indent=2); print(s)
    if a.output: open(a.output,'w').write(s+'\n')
if __name__=='__main__': main()
