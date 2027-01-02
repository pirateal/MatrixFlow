#!/usr/bin/env python3
"""CPU-only D3Q19 BGK lattice-Boltzmann flow around a spherical obstacle."""
import argparse, json, time
from pathlib import Path
import numpy as np

C = np.array([
 [0,0,0],[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1],
 [1,1,0],[-1,-1,0],[1,-1,0],[-1,1,0],
 [1,0,1],[-1,0,-1],[1,0,-1],[-1,0,1],
 [0,1,1],[0,-1,-1],[0,1,-1],[0,-1,1]], dtype=np.int8)
W = np.array([1/3]+[1/18]*6+[1/36]*12, dtype=np.float64)
OPP = np.array([0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15,18,17])

def equilibrium(rho, u):
    cu = np.einsum('qd,dxyz->qxyz', C, u, optimize=True)
    u2 = np.sum(u*u, axis=0)
    return W[:,None,None,None]*rho[None,...]*(1+3*cu+4.5*cu*cu-1.5*u2[None,...])

def run(n=48, steps=80, tau=0.62):
    if n < 16 or steps < 1 or tau <= 0.5:
        raise ValueError("require n>=16, steps>=1 and tau>0.5")
    x,y,z=np.indices((n,n,n), dtype=np.float64)
    centre=(n-1)/2
    radius=max(3,n/9)
    solid=(x-centre)**2+(y-centre)**2+(z-centre)**2 <= radius**2
    rho=np.ones((n,n,n), dtype=np.float64)
    u=np.zeros((3,n,n,n), dtype=np.float64)
    u[0]=0.035
    u[:,solid]=0
    f=equilibrium(rho,u)
    started=time.perf_counter()
    mass0=float(rho.sum())
    for _ in range(steps):
        rho=f.sum(axis=0)
        u=np.einsum('qd,qxyz->dxyz', C, f, optimize=True)/np.maximum(rho,1e-20)[None,...]
        u[:,solid]=0
        feq=equilibrium(rho,u)
        post=f-(f-feq)/tau
        streamed=np.empty_like(post)
        for q,(cx,cy,cz) in enumerate(C):
            streamed[q]=np.roll(post[q], shift=(int(cx),int(cy),int(cz)), axis=(0,1,2))
        # Half-way bounce-back at solid lattice sites.
        streamed[:,solid]=post[OPP][:,solid]
        f=streamed
    elapsed=time.perf_counter()-started
    rho=f.sum(axis=0)
    vel=np.einsum('qd,qxyz->dxyz',C,f,optimize=True)/np.maximum(rho,1e-20)[None,...]
    vel[:,solid]=0
    speed=np.sqrt(np.sum(vel*vel,axis=0))
    mass=float(rho.sum())
    if not np.isfinite(speed).all() or not np.isfinite(mass):
        raise RuntimeError("non_finite_simulation_state")
    if mass <= 0:
        raise RuntimeError("non_positive_mass")
    # Export compact normalized speed volume for an interactive browser slice viewer.
    scale=float(np.percentile(speed[~solid],99.5)) or 1.0
    volume=np.clip(speed/scale,0,1)
    volume[solid]=0
    volume_u8=np.rint(volume*255).astype(np.uint8)
    result={
      "model":"D3Q19 BGK lattice Boltzmann","device":"CPU only",
      "dimensions":[n,n,n],"steps":steps,"tau":tau,"obstacle":"solid sphere",
      "mass_initial":mass0,"mass_final":mass,"relative_mass_drift":(mass-mass0)/mass0,
      "elapsed_seconds":elapsed,"lattice_updates":n**3*steps,
      "lattice_updates_per_second":n**3*steps/max(elapsed,1e-12),
      "max_speed":float(speed.max()),"mean_fluid_speed":float(speed[~solid].mean()),
      "obstacle_cells":int(solid.sum()),"volume_shape":[n,n,n],
      "speed_u8":volume_u8.transpose(2,1,0).reshape(-1).tolist(),
      "slice_z":n//2
    }
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--size",type=int,default=48)
    p.add_argument("--steps",type=int,default=80)
    p.add_argument("--output",default="site/data.json")
    a=p.parse_args()
    data=run(a.size,a.steps)
    out=Path(a.output); out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(data,separators=(",",":")))
    summary={k:v for k,v in data.items() if k!="speed_u8"}
    print(json.dumps(summary,sort_keys=True))
if __name__=="__main__": main()
