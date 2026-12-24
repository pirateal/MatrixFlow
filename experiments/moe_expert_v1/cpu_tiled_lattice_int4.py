#!/usr/bin/env python3
"""CPU prototype: tiled low-rank factors plus packed signed INT4 residual."""
import argparse, json, platform, sys, time
import numpy as np

def pack_int4(x):
    q=np.asarray(x,dtype=np.int8).ravel()
    if np.any(q < -8) or np.any(q > 7): raise ValueError("INT4 out of range")
    u=(q.astype(np.int16)&15).astype(np.uint8)
    if u.size&1: u=np.append(u,np.uint8(0))
    return bytes((u[0::2] | (u[1::2]<<4)).tolist())

def unpack_int4(data,count):
    b=np.frombuffer(data,dtype=np.uint8)
    out=np.empty(b.size*2,dtype=np.int8)
    lo=(b&15).astype(np.int8); hi=(b>>4).astype(np.int8)
    out[0::2]=(lo^8)-8; out[1::2]=(hi^8)-8
    return out[:count]

def quantize_int4(x):
    scale=float(np.max(np.abs(x))/7.0) if x.size else 1.0
    if scale==0: scale=1.0
    q=np.clip(np.rint(x/scale),-7,7).astype(np.int8)
    return pack_int4(q),scale

class TiledLattice:
    def __init__(self,w,tile,rank):
        self.shape=w.shape; self.tile=tile; self.blocks=[]
        m,n=w.shape
        for i in range(0,m,tile):
            row=[]
            for j in range(0,n,tile):
                a=w[i:i+tile,j:j+tile].astype(np.float32,copy=False)
                u,s,vt=np.linalg.svd(a,full_matrices=False); r=min(rank,len(s))
                left=(u[:,:r]*s[:r]).astype(np.float16)
                right=vt[:r,:].astype(np.float16)
                approx=left.astype(np.float32)@right.astype(np.float32)
                packed,scale=quantize_int4(a-approx)
                row.append((left,right,packed,scale,a.shape))
            self.blocks.append(row)
    def matvec(self,x):
        m,n=self.shape; y=np.zeros(m,dtype=np.float32)
        for bi,row in enumerate(self.blocks):
            i=bi*self.tile
            for bj,(left,right,packed,scale,shape) in enumerate(row):
                j=bj*self.tile; h,w=shape; xv=x[j:j+w]
                base=left.astype(np.float32)@(right.astype(np.float32)@xv)
                residual=unpack_int4(packed,h*w).reshape(h,w).astype(np.float32)*scale
                y[i:i+h]+=base+residual@xv
        return y
    def storage_bytes(self):
        return sum(left.nbytes+right.nbytes+len(packed)+4
                   for row in self.blocks for left,right,packed,scale,shape in row)

def timed(fn,repeats=5):
    fn(); samples=[]
    for _ in range(repeats):
        t=time.perf_counter(); fn(); samples.append(time.perf_counter()-t)
    return float(np.median(samples))

def run(sizes,tile,rank,seed=20261224):
    rng=np.random.default_rng(seed); rows=[]
    for n in sizes:
        a=rng.standard_normal((n,n),dtype=np.float32)
        b=rng.standard_normal((n,n),dtype=np.float32)
        w=(a@b.T/np.sqrt(n)).astype(np.float32)
        u=rng.standard_normal((n,6),dtype=np.float32)
        v=rng.standard_normal((6,n),dtype=np.float32)
        w+=(u@v/6.0).astype(np.float32)
        x=rng.standard_normal(n,dtype=np.float32); ref=w@x
        dense_t=timed(lambda:w@x,9)
        t0=time.perf_counter(); model=TiledLattice(w,tile,rank); build=time.perf_counter()-t0
        err=model.matvec(x)-ref
        lattice_t=timed(lambda:model.matvec(x),5)
        dense_bytes=w.nbytes; stored=model.storage_bytes()
        rows.append(dict(n=n,tile=tile,rank=rank,dense_fp32_bytes=dense_bytes,
          lattice_bytes_estimated=stored,storage_ratio=stored/dense_bytes,
          relative_l2_output_error=float(np.linalg.norm(err)/(np.linalg.norm(ref)+1e-12)),
          max_abs_output_error=float(np.max(np.abs(err))),
          dense_matvec_ms=dense_t*1e3,lattice_matvec_ms=lattice_t*1e3,
          lattice_build_seconds=build,matvec_speed_ratio_dense_over_lattice=dense_t/lattice_t))
    return dict(experiment="MatrixFlow tiled low-rank lattice + packed INT4 residual",
      seed=seed,numpy=np.__version__,python=sys.version.split()[0],platform=platform.platform(),
      backend="NumPy CPU (no GPU)",notes=[
       "INT4 residuals packed two signed values per byte.",
       "Factors are FP16; residual scale is FP32 per tile.",
       "Storage excludes Python object/allocator overhead.",
       "Timings include Python tile-loop overhead; no optimized kernel is used.",
       "Approximate representation is lossy, not lossless."],results=rows)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--sizes",default="128,256,512"); p.add_argument("--tile",type=int,default=32)
    p.add_argument("--rank",type=int,default=8); p.add_argument("--output",default="matrixflow_tiled_lattice_results.json")
    args=p.parse_args()
    probe=np.arange(-8,8,dtype=np.int8)
    assert np.array_equal(unpack_int4(pack_int4(probe),len(probe)),probe)
    rng=np.random.default_rng(7)
    for count in (1,3,31,64):
        q=rng.integers(-7,8,size=count,dtype=np.int8)
        assert np.array_equal(unpack_int4(pack_int4(q),count),q)
    report=run(tuple(map(int,args.sizes.split(","))),args.tile,args.rank)
    with open(args.output,"w",encoding="utf-8") as f: json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
