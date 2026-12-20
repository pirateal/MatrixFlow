"""Small CPU benchmark for token-adaptive lattice execution."""
import argparse, json, time
import torch
from adaptive_lattice import adaptive_lattice_matmul

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--out",type=int,default=1024)
    p.add_argument("--in-features",type=int,default=2048)
    p.add_argument("--tile-in",type=int,default=64)
    p.add_argument("--active-fraction",type=float,default=0.5)
    p.add_argument("--repeats",type=int,default=5)
    a=p.parse_args()
    torch.manual_seed(7)
    w=torch.randn(a.out,a.in_features); x=torch.randn(a.batch,a.in_features)
    dense=[]; adaptive=[]
    for _ in range(a.repeats):
        t=time.perf_counter(); y=x@w.T; dense.append((time.perf_counter()-t)*1000)
    for _ in range(a.repeats):
        t=time.perf_counter(); r=adaptive_lattice_matmul(w,x,a.tile_in,a.active_fraction); adaptive.append((time.perf_counter()-t)*1000)
    ref=x@w.T
    rel=(torch.linalg.vector_norm(ref-r.output)/torch.linalg.vector_norm(ref).clamp_min(1e-12)).item()
    print(json.dumps({"shape":[a.batch,a.out,a.in_features],"active_fraction":a.active_fraction,
      "mac_fraction":r.mac_fraction,"relative_l2_error":rel,
      "dense_ms_median":sorted(dense)[len(dense)//2],
      "adaptive_ms_median":sorted(adaptive)[len(adaptive)//2],
      "note":"CPU Python reference; timings include adaptive selection and gather overhead."},indent=2))
if __name__=="__main__": main()
