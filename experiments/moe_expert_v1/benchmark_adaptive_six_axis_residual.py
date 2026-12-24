import argparse,json,statistics,time
import numpy as np
from six_axis_braid import make_cp_tensor
from adaptive_six_axis_residual import AdaptiveSixAxisWeights

def main():
 p=argparse.ArgumentParser()
 p.add_argument("--shape",default="8,8,6,6,4,4");p.add_argument("--rank",type=int,default=2)
 p.add_argument("--batch",type=int,default=16);p.add_argument("--keep-fraction",type=float,default=.2)
 p.add_argument("--iterations",type=int,default=80);p.add_argument("--output",default="adaptive_cpu_report.json")
 a=p.parse_args(); shape=tuple(map(int,a.shape.split(",")))
 w,_=make_cp_tensor(shape,3,27); rng=np.random.default_rng(28)
 outn=int(np.prod(shape[0::2])); inn=int(np.prod(shape[1::2]))
 r=np.zeros((outn,inn),np.float32)
 for _ in range(max(1,inn//8)):
  rr=rng.integers(outn); cc=rng.integers(inn); r[rr,cc]+=rng.normal(scale=.25)
 w=w+r.reshape(tuple(shape[0::2])+tuple(shape[1::2])).transpose(0,3,1,4,2,5)
 xcal=rng.normal(size=(64,shape[1],shape[3],shape[5])).astype(np.float32)
 scales=np.geomspace(.2,3.0,inn).astype(np.float32); xcal.reshape(64,-1)[:]*=scales
 xt=rng.normal(size=(a.batch,shape[1],shape[3],shape[5])).astype(np.float32); xt.reshape(a.batch,-1)[:]*=scales
 models={mode:AdaptiveSixAxisWeights.fit(w,xcal,a.rank,keep_fraction=a.keep_fraction,iterations=a.iterations,seed=29,selection=mode) for mode in ("magnitude","activation")}
 yd=np.einsum('oiajbk,xijk->xoab',w,xt,optimize=True)
 report={"experiment":"Activation-aware adaptive six-axis residual v0.1","backend":"NumPy CPU FP32","shape":shape,"rank":a.rank,"batch":a.batch,"keep_fraction":a.keep_fraction,"dense_bytes":models["activation"].dense_bytes,"models":{},"notes":"Synthetic CP background plus sparse perturbations; nonuniform calibration input energy. Packed INT4 storage is estimated. No pretrained weights or CUDA."}
 for mode,m in models.items():
  yp=m.project(xt); err=float(np.linalg.norm(yp-yd)/(np.linalg.norm(yd)+1e-30)); t=[]
  for _ in range(9):
   s=time.perf_counter();m.project(xt);t.append((time.perf_counter()-s)*1e3)
  report["models"][mode]={"estimated_bytes":m.estimated_bytes,"storage_ratio":m.dense_bytes/m.estimated_bytes,"projection_relative_error":err,"median_projection_ms":statistics.median(t),"selected_blocks":len(m.blocks)}
 result=json.dumps(report,indent=2); print(result)
 with open(a.output,"w") as f:f.write(result+"\n")
if __name__=="__main__":main()
