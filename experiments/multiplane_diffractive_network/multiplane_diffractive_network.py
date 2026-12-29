#!/usr/bin/env python3
"""Programmable multi-plane phase-only diffractive network."""
from __future__ import annotations
import argparse,json,platform,sys,time
from pathlib import Path
import numpy as np

def propagate(field,wavelength=532e-9,spacing=8e-6,distance=0.008):
 n=field.shape[0]; f=np.fft.fftfreq(n,d=spacing); fx,fy=np.meshgrid(f,f,indexing="xy")
 q=wavelength**-2-fx**2-fy**2
 h=np.exp(2j*np.pi*distance*np.sqrt(np.maximum(q,0))); h[q<0]=0
 return np.fft.ifft2(np.fft.fft2(field)*h)

def make_inputs(n=32,angles=range(-8,9)):
 x=(np.arange(n)-n//2)/n; xx,yy=np.meshgrid(x,x,indexing="xy")
 ap=np.exp(-(xx**2+yy**2)/(2*0.19**2))
 return np.asarray([ap*np.exp(1j*2*np.pi*np.sin(np.deg2rad(a))*xx*1.5e6) for a in angles])

def detector_masks(n=32):
 yy,xx=np.mgrid[:n,:n]; centers=[(n//2,n//2-8),(n//2,n//2),(n//2,n//2+8)]
 return np.asarray([((yy-y)**2+(xx-x)**2<=3**2) for y,x in centers])

def forward(inputs,phases,wavelength=532e-9,spacing=8e-6,distance=0.008):
 out=[]
 for field in inputs:
  u=field
  for phase in phases: u=propagate(u,wavelength,spacing,distance)*np.exp(1j*phase)
  out.append(propagate(u,wavelength,spacing,distance))
 return np.asarray(out)

def objective(fields,masks,labels):
 scores=np.einsum("sxy,dxy->sd",np.abs(fields)**2,masks)/(masks.sum(axis=(1,2))[None,:]+1e-15)
 logits=scores/(scores.max(axis=1,keepdims=True)+1e-15)*8.; logits-=logits.max(axis=1,keepdims=True)
 probs=np.exp(logits); probs/=probs.sum(axis=1,keepdims=True); labels=np.asarray(labels,dtype=int); rows=np.arange(len(labels))
 return (float(-np.mean(np.log(probs[rows,labels]+1e-15))),
         float(np.mean(np.argmax(scores,axis=1)==labels)),scores.tolist(),
         float(np.mean(scores[rows,labels]/(scores.sum(axis=1)+1e-15))))

def quantize(phases,levels):
 return np.round((phases%(2*np.pi))*levels/(2*np.pi))*(2*np.pi/levels)

def optimize(inputs,masks,labels,planes,iterations,seed):
 rng=np.random.default_rng(seed); phases=rng.uniform(-np.pi,np.pi,(planes,32,32))
 base=objective(forward(inputs,np.zeros_like(phases)),masks,labels); best=phases.copy(); bestloss=float("inf")
 for step in range(iterations):
  delta=rng.choice((-1.,1.),phases.shape); ck=.18/((step+1)**.101); ak=.32/((step+1)**.602)
  lp=objective(forward(inputs,phases+ck*delta),masks,labels)[0]
  lm=objective(forward(inputs,phases-ck*delta),masks,labels)[0]
  cand=phases-ak*((lp-lm)/(2*ck))*delta; loss=objective(forward(inputs,cand),masks,labels)[0]
  if loss<bestloss: bestloss,best=loss,cand.copy()
  phases=cand
 return base,best

def robustness(inputs,masks,labels,phases,rng,trials=24):
 result={}
 for bits in (1,2,3,4):
  q=quantize(phases,2**bits)
  loss,acc,scores,share=objective(forward(inputs,q),masks,labels)
  result[f"{bits}_bit"]={"cross_entropy":loss,"routing_accuracy":acc,
    "target_detector_share":share,"detector_scores":scores}
  for sigma in (.02,.04,.08,.16):
   accs=[]; losses=[]; shares=[]
   for _ in range(trials):
    tested=q+rng.normal(0,sigma,q.shape)
    nl,na,ns,nshare=objective(forward(inputs,tested),masks,labels)
    accs.append(na); losses.append(nl); shares.append(nshare)
   result[f"{bits}_bit_noise_{sigma:.2f}_rad"]={
    "trials":trials,"routing_accuracy_mean":float(np.mean(accs)),
    "routing_accuracy_std":float(np.std(accs)),
    "routing_accuracy_min":float(np.min(accs)),
    "routing_accuracy_max":float(np.max(accs)),
    "cross_entropy_mean":float(np.mean(losses)),
    "cross_entropy_std":float(np.std(losses)),
    "target_detector_share_mean":float(np.mean(shares))}
 return result

def run(output:Path,iterations=800):
 start=time.perf_counter()
 inputs=make_inputs()
 heldout=make_inputs(angles=(-7.5,-6.5,-5.5,-4.5,-3.5,-2.5,-1.5,-0.5,0.5,1.5,2.5,3.5,4.5,5.5,6.5,7.5))
 masks=detector_masks()
 labels=np.asarray([0]*6+[1]*5+[2]*6)
 experiments=[]
 for planes,seed in ((2,20261230),(3,20261231)):
  base,phases=optimize(inputs,masks,labels,planes,iterations,seed)
  trained=objective(forward(inputs,phases),masks,labels)
  held_labels=np.asarray([0]*6+[1]*5+[2]*5)
  held_full=objective(forward(heldout,phases),masks,held_labels)
  held_q3=objective(forward(heldout,quantize(phases,8)),masks,held_labels)
  pack=lambda v:dict(zip(("cross_entropy","routing_accuracy","detector_scores","target_detector_share"),v))
  experiments.append({
   "phase_planes":planes,"propagation_gaps":planes+1,"iterations":iterations,
   "baseline":{"cross_entropy":base[0],"routing_accuracy":base[1],"detector_scores":base[2],"target_detector_share":base[3]},
   "optimized":{"cross_entropy":trained[0],"routing_accuracy":trained[1],"detector_scores":trained[2],"target_detector_share":trained[3]},
   "robustness_sweep":robustness(inputs,masks,labels,phases,np.random.default_rng(seed+1000)),
   "heldout_intermediate_angles":{"angles_deg":[-7.5,-6.5,-5.5,-4.5,-3.5,-2.5,-1.5,-0.5,0.5,1.5,2.5,3.5,4.5,5.5,6.5,7.5],
    "full_precision":pack(held_full),"3_bit_quantized":pack(held_q3)},
   "optimizer":"deterministic SPSA","best_loss_improved":bool(trained[0]<base[0])})
 report={"schema":"matrixflow-multiplane-diffractive-network-v2",
  "environment":{"machine":platform.machine(),"python":sys.version.split()[0],"numpy":np.__version__},
  "model":{"grid":[32,32],"input_channels":17,"target_labels":[0,0,0,0,0,0,1,1,1,1,1,2,2,2,2,2,2],"heldout_channels":16,"heldout_labels":[0,0,0,0,0,0,1,1,1,1,1,2,2,2,2,2],"detector_channels":3,"scalar_wave_model":True,
   "phase_quantization_bits_tested":[1,2,3,4],"phase_noise_radians_tested":[0.,.02,.04,.08,.16]},
  "experiments":experiments,"elapsed_seconds":time.perf_counter()-start}
 output.mkdir(parents=True,exist_ok=True)
 (output/"multiplane-report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
 print(json.dumps(report,indent=2,sort_keys=True))
 return report

if __name__=="__main__":
 p=argparse.ArgumentParser(); p.add_argument("--output-dir",type=Path,default=Path("multiplane-results")); p.add_argument("--iterations",type=int,default=800)
 a=p.parse_args(); run(a.output_dir,a.iterations)
