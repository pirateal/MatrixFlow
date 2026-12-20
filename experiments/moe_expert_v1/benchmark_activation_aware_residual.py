"""Compare coefficient-energy and activation-energy residual selection."""
import argparse, json
from pathlib import Path
import torch
from activation_aware_residual import pack_activation_aware_residual
from matrixflow_moe_sparse_residual import pack_sparse_block_residual

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--experts",type=int,default=8); p.add_argument("--out",type=int,default=128)
    p.add_argument("--in-features",type=int,default=256); p.add_argument("--tile-out",type=int,default=32)
    p.add_argument("--tile-in",type=int,default=64); p.add_argument("--samples",type=int,default=128)
    p.add_argument("--keep",type=float,default=0.25); p.add_argument("--seed",type=int,default=17)
    p.add_argument("--output",type=Path,default=None); a=p.parse_args()
    torch.manual_seed(a.seed)
    r=torch.randn(a.experts,a.out,a.in_features)
    x=torch.randn(a.samples,a.in_features); x[:,a.in_features//2:]*=0.15
    coeff,_=pack_sparse_block_residual(r,a.tile_out,a.tile_in,a.keep)
    aware=pack_activation_aware_residual(r,x,a.tile_out,a.tile_in,a.keep)
    cs={tuple(v) for v in coeff.coordinates.tolist()}; ats={tuple(v) for v in aware.residual.coordinates.tolist()}
    report={"experiment":"activation-aware residual ranking","device":"CPU","shape":list(r.shape),
      "samples":a.samples,"keep_fraction":a.keep,"blocks":aware.residual.active_blocks,
      "coordinate_overlap_fraction":len(cs&ats)/max(1,len(cs|ats)),
      "activation_score_captured":aware.selected_score_fraction,
      "total_activation_score":aware.total_score,
      "caveats":["Synthetic residuals and anisotropic activations only.",
      "Mechanism test, not language-model quality or speed result."]}
    rendered=json.dumps(report,indent=2); print(rendered)
    if a.output:
        a.output.parent.mkdir(parents=True,exist_ok=True); a.output.write_text(rendered+"\\n",encoding="utf-8")
if __name__=="__main__": main()
