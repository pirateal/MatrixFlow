"""Inspect real Mixtral-style MoE expert tensors and benchmark six-axis CP on CPU.
Weights are read lazily from a local safetensors checkpoint. No model code is executed.
"""
from __future__ import annotations
import argparse, json, re, statistics, time
from pathlib import Path
import numpy as np
from safetensors import safe_open
from six_axis_braid import SixAxisCPWeights

KEY_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.(w1|w2|w3)\.weight$")

def balanced_three_factors(n: int) -> tuple[int,int,int]:
    """Choose a 3-axis factorization that maximizes the smallest axis.

    The previous greedy prime assignment could produce an unnecessarily short
    axis (for example 384 -> 12 x 8 x 4), artificially capping CP rank. Search
    divisor triples and prefer the most balanced valid geometry.
    """
    if n < 1:
        raise ValueError("dimension must be positive")
    best = None
    best_key = None
    limit_a = int(round(n ** (1.0 / 3.0))) + 2
    for a in range(1, limit_a + 1):
        if n % a:
            continue
        remainder = n // a
        for b in range(a, int(remainder ** 0.5) + 1):
            if remainder % b:
                continue
            c = remainder // b
            if c < b:
                continue
            # Maximize the smallest axis, then minimize the largest axis.
            key = (a, -c, -b)
            if best_key is None or key > best_key:
                best_key = key
                best = (c, b, a)
    if best is None:
        return (n, 1, 1)
    return best

def matrix_to_six_axis(weight):
    if weight.ndim!=2: raise ValueError("expert projection must be a 2D matrix")
    od=balanced_three_factors(weight.shape[0]); idims=balanced_three_factors(weight.shape[1])
    tensor=weight.reshape(*od,*idims).transpose(0,3,1,4,2,5).copy()
    return tensor,od,idims

def six_axis_to_matrix(tensor):
    if tensor.ndim!=6: raise ValueError("six-axis tensor required")
    grouped=tensor.transpose(0,2,4,1,3,5)
    return grouped.reshape(int(np.prod(tensor.shape[0::2])),int(np.prod(tensor.shape[1::2])))

def discover_expert_keys(path):
    found=[]
    with safe_open(path,framework="np") as f:
        for key in f.keys():
            m=KEY_RE.search(key)
            if m: found.append({"key":key,"layer":int(m.group(1)),"expert":int(m.group(2)),"projection":m.group(3)})
    return found

def run(args):
    entries=discover_expert_keys(args.checkpoint)
    selected=sorted([e for e in entries if e["layer"]==args.layer and e["projection"]==args.projection],key=lambda e:e["expert"])[:args.max_experts]
    if not selected: raise RuntimeError(f"No matching expert tensors for layer={args.layer}, projection={args.projection}; found {len(entries)} expert tensors")
    results=[]
    with safe_open(args.checkpoint,framework="np") as f:
        for item in selected:
            w=np.asarray(f.get_tensor(item["key"]),dtype=np.float32)
            tensor,od,idims=matrix_to_six_axis(w)
            model=SixAxisCPWeights.fit(tensor,args.rank,args.iterations,args.seed+item["expert"])
            reconstructed=six_axis_to_matrix(model.reconstruct())
            rng=np.random.default_rng(args.seed+1000+item["expert"])
            x=rng.normal(size=(args.batch,w.shape[1])).astype(np.float32)
            dense_y=x@w.T; x6=x.reshape(args.batch,*idims)
            cp_y=model.project(x6).reshape(args.batch,-1)
            td=[]; tc=[]
            for _ in range(args.repeats):
                t=time.perf_counter(); x@w.T; td.append((time.perf_counter()-t)*1e3)
                t=time.perf_counter(); model.project(x6); tc.append((time.perf_counter()-t)*1e3)
            results.append({**item,"weight_shape":list(w.shape),"six_axis_shape":list(tensor.shape),
                "dense_fp32_bytes":int(w.size*4),"cp_factor_bytes":model.storage_bytes,
                "storage_ratio":float(w.size*4/model.storage_bytes),
                "weight_relative_error":float(np.linalg.norm(reconstructed-w)/(np.linalg.norm(w)+1e-30)),
                "random_activation_projection_relative_error":float(np.linalg.norm(cp_y-dense_y)/(np.linalg.norm(dense_y)+1e-30)),
                "dense_median_ms":statistics.median(td),"cp_median_ms":statistics.median(tc),
                "factor_shapes":[list(a.shape) for a in model.factors],"fit_error":model.fit_error})
    return {"experiment":"Real MoE checkpoint six-axis CP inspection v0.1","checkpoint":str(Path(args.checkpoint).resolve()),
        "layer":args.layer,"projection":args.projection,"rank":args.rank,"iterations":args.iterations,
        "batch":args.batch,"activation_source":"independent Gaussian probe; not model-captured activations",
        "selected_experts":len(results),"results":results,
        "warning":"These are real checkpoint weight tensors, but activation projection errors use random Gaussian probes. This is not task-quality validation. CP CPU path is a reference, not an optimized kernel."}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True,help="Local .safetensors checkpoint file")
    p.add_argument("--layer",type=int,default=0); p.add_argument("--projection",choices=["w1","w2","w3"],default="w1")
    p.add_argument("--max-experts",type=int,default=2); p.add_argument("--rank",type=int,default=4)
    p.add_argument("--iterations",type=int,default=30); p.add_argument("--batch",type=int,default=16)
    p.add_argument("--repeats",type=int,default=7); p.add_argument("--seed",type=int,default=17)
    p.add_argument("--output",default="real_moe_cp_report.json")
    a=p.parse_args(); result=run(a); s=json.dumps(result,indent=2); print(s); Path(a.output).write_text(s+"\n",encoding="utf-8")
if __name__=="__main__": main()
