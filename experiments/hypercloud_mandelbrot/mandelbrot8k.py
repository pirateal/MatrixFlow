#!/usr/bin/env python3
"""CPU-only, eight-shard Mandelbrot renderer for MatrixFlow HyperCloud."""
from __future__ import annotations
import argparse, hashlib, json, math, struct, zlib
from pathlib import Path
import numpy as np

W, H, MAX_ITER = 7680, 4320, 220
XMIN, XMAX, YMIN, YMAX = -2.15, 0.75, -1.10, 1.10
ROOT = Path("artifacts/mandelbrot8k")

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1<<20),b""): h.update(b)
    return h.hexdigest()

def chunk(tag, data):
    return struct.pack(">I",len(data))+tag+data+struct.pack(">I",zlib.crc32(tag+data)&0xffffffff)

def write_png(path, rgb):
    h,w,_=rgb.shape
    raw=b"".join(b"\0"+rgb[y].tobytes() for y in range(h))
    data=(b"\x89PNG\r\n\x1a\n"+
          chunk(b"IHDR",struct.pack(">2I5B",w,h,8,2,0,0,0))+
          chunk(b"IDAT",zlib.compress(raw,6))+chunk(b"IEND",b""))
    Path(path).write_bytes(data)

def shard(index, total):
    if not 0 <= index < total: raise ValueError("invalid shard index")
    y0=index*H//total; y1=(index+1)*H//total
    xs=np.linspace(XMIN,XMAX,W,dtype=np.float64)[None,:]
    ys=np.linspace(YMAX,YMIN,H,dtype=np.float64)[y0:y1,None]
    cr=np.broadcast_to(xs,(y1-y0,W)); ci=np.broadcast_to(ys,(y1-y0,W))
    zr=np.zeros_like(cr); zi=np.zeros_like(ci)
    alive=np.ones(cr.shape,dtype=bool)
    smooth=np.full(cr.shape,65535,dtype=np.uint16)
    for n in range(MAX_ITER):
        zr0=zr[alive]; zi0=zi[alive]
        cr0=cr[alive]; ci0=ci[alive]
        nr=zr0*zr0-zi0*zi0+cr0
        ni=2.0*zr0*zi0+ci0
        zr[alive]=nr; zi[alive]=ni
        escaped=(nr*nr+ni*ni)>256.0
        if np.any(escaped):
            rows,cols=np.nonzero(alive)
            er=rows[escaped]; ec=cols[escaped]
            mag=np.sqrt(nr[escaped]*nr[escaped]+ni[escaped]*ni[escaped])
            mu=n+1.0-np.log2(np.maximum(np.log(np.maximum(mag,1.000001)),1e-12))
            smooth[er,ec]=np.clip(mu*128.0,0,65534).astype(np.uint16)
            alive[er,ec]=False
        if not alive.any(): break
    ROOT.mkdir(parents=True,exist_ok=True)
    out=ROOT/f"escape-{index:02d}.npy"
    np.save(out,smooth,allow_pickle=False)
    meta={"worker":index,"workers":total,"y_start":y0,"y_end":y1,
          "shape":list(smooth.shape),"sha256":sha256(out),
          "escaped":int(np.count_nonzero(smooth!=65535))}
    (ROOT/f"worker-{index:02d}.json").write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta))

def palettes(v):
    t=np.clip(v.astype(np.float32)/(MAX_ITER*128.0),0,1)
    # Three deterministic colour maps derived only from escape-time values.
    a=np.stack([np.clip(1.8*t,0,1),
                np.clip(1.8*t-0.35,0,1),
                np.clip(1.5-1.7*t,0,1)],axis=-1)
    b=np.stack([np.clip(0.15+1.2*t,0,1),
                np.clip(0.25+0.8*np.sin(np.pi*t),0,1),
                np.clip(0.35+1.1*(1-t),0,1)],axis=-1)
    c=np.stack([np.clip(0.15+2.0*t,0,1),
                np.clip(0.05+1.6*t*t,0,1),
                np.clip(0.35+1.5*(1-t),0,1)],axis=-1)
    maps=[]
    for p in (a,b,c):
        rgb=(p*255).astype(np.uint8)
        rgb[v==65535]=[5,7,18]
        maps.append(rgb)
    return maps

def merge(total):
    parts=[]
    for i in range(total):
        p=ROOT/f"escape-{i:02d}.npy"
        m=json.loads((ROOT/f"worker-{i:02d}.json").read_text())
        if sha256(p)!=m["sha256"]: raise RuntimeError(f"shard digest mismatch: {i}")
        arr=np.load(p,allow_pickle=False)
        if list(arr.shape)!=m["shape"]: raise RuntimeError(f"shard shape mismatch: {i}")
        parts.append(arr)
    field=np.concatenate(parts,axis=0)
    if field.shape!=(H,W): raise RuntimeError(f"assembled shape mismatch: {field.shape}")
    names=("matrixflow-mandelbrot-8k-inferno.png",
           "matrixflow-mandelbrot-8k-ocean.png",
           "matrixflow-mandelbrot-8k-electric.png")
    for name,rgb in zip(names,palettes(field)):
        write_png(ROOT/name,rgb)
        print(f"{name} {W}x{H} sha256={sha256(ROOT/name)}")
    manifest={"renderer":"MatrixFlow HyperCloud CPU Mandelbrot",
              "dimensions":[W,H],"workers":total,"max_iterations":MAX_ITER,
              "shard_count":len(parts),"shard_digests":[sha256(ROOT/f"escape-{i:02d}.npy") for i in range(total)],
              "images":list(names),"device":"CPU only","verified":True}
    (ROOT/"manifest.json").write_text(json.dumps(manifest,indent=2))
    print(json.dumps(manifest,indent=2))

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="cmd",required=True)
    s=sub.add_parser("shard"); s.add_argument("--index",type=int,required=True); s.add_argument("--total",type=int,default=8)
    m=sub.add_parser("merge"); m.add_argument("--total",type=int,default=8)
    a=p.parse_args()
    shard(a.index,a.total) if a.cmd=="shard" else merge(a.total)
if __name__=="__main__": main()
