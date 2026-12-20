"""Compare activation-only and static-weight-aware token routing."""
import argparse, json, time
import torch
from adaptive_lattice import adaptive_lattice_matmul
from weight_aware_lattice import WeightAwareLattice

def median_ms(fn, repeats):
    values=[]
    for _ in range(repeats):
        t=time.perf_counter(); fn(); values.append((time.perf_counter()-t)*1000)
    return sorted(values)[len(values)//2]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--out",type=int,default=512)
    p.add_argument("--in-features",type=int,default=1024)
    p.add_argument("--tile-in",type=int,default=32)
    p.add_argument("--active-fraction",type=float,default=0.25)
    p.add_argument("--repeats",type=int,default=5)
    a=p.parse_args()
    if a.in_features % a.tile_in: p.error("--tile-in must divide --in-features")
    torch.manual_seed(19)
    w=torch.randn(a.out,a.in_features); x=torch.randn(a.batch,a.in_features)
    dense=x@w.T
    engine=WeightAwareLattice(w,a.tile_in)
    act=adaptive_lattice_matmul(w,x,a.tile_in,a.active_fraction)
    aware=engine(x,a.active_fraction)
    def err(y): return (torch.linalg.vector_norm(dense-y)/torch.linalg.vector_norm(dense).clamp_min(1e-12)).item()
    report={
      "shape":[a.batch,a.out,a.in_features],"active_fraction":a.active_fraction,
      "mac_fraction":aware.mac_fraction,
      "activation_only_relative_l2_error":err(act.output),
      "weight_aware_relative_l2_error":err(aware.output),
      "dense_ms_median":median_ms(lambda: x@w.T,a.repeats),
      "activation_only_ms_median":median_ms(lambda: adaptive_lattice_matmul(w,x,a.tile_in,a.active_fraction),a.repeats),
      "weight_aware_ms_median":median_ms(lambda: engine(x,a.active_fraction),a.repeats),
      "weight_metadata_bytes":engine.weight_energy.numel()*engine.weight_energy.element_size(),
      "note":"Synthetic CPU reference. Static weight metadata can be reused; timings include Python selection and gather overhead. Lower MAC count is not a speedup claim."
    }
    print(json.dumps(report,indent=2))
if __name__=="__main__": main()
