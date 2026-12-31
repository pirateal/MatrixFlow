#!/usr/bin/env python3
import argparse,array,hashlib,json,sys
from pathlib import Path
from PIL import Image
p=argparse.ArgumentParser()
for name in ("input-dir","output-dir"): p.add_argument("--"+name,required=True)
for name in ("width","height","iterations","workers"): p.add_argument("--"+name,required=True,type=int)
a=p.parse_args(); src=Path(a.input_dir); out=Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
if sys.byteorder!="little": raise SystemExit("little-endian host required")
expected=a.width*a.height*2
serial=(src/"serial.raw").read_bytes()
if len(serial)!=expected: raise SystemExit("serial reference size mismatch")
raws=[]; metas=[]
for i in range(a.workers):
 raw=(src/f"worker-{i}.raw").read_bytes()
 if len(raw)!=expected: raise SystemExit(f"worker {i} raw size mismatch")
 meta=json.loads((src/f"worker-{i}.json").read_text())
 if meta["worker_id"]!=i or meta["worker_count"]!=a.workers: raise SystemExit(f"worker {i} identity mismatch")
 raws.append(raw); metas.append(meta)
merged=bytearray(expected); tile=64; nx=(a.width+tile-1)//tile; ny=(a.height+tile-1)//tile
for tid in range(nx*ny):
 owner=tid%a.workers; tx=tid%nx; ty=tid//nx
 x0,y0=tx*tile,ty*tile; x1,y1=min(x0+tile,a.width),min(y0+tile,a.height)
 rowbytes=(x1-x0)*2
 for y in range(y0,y1):
  start=(y*a.width+x0)*2; merged[start:start+rowbytes]=raws[owner][start:start+rowbytes]
if merged!=serial:
 idx=next(i for i,(x,y) in enumerate(zip(merged,serial)) if x!=y)
 raise SystemExit(f"distributed output mismatch at byte {idx}")
if any(m["pixels"]<=0 or m["tiles"]<=0 for m in metas): raise SystemExit("worker did not receive tiles")
def sha(b): return hashlib.sha256(b).hexdigest()
serial_meta=json.loads((src/"serial.json").read_text())
serial_s=float(serial_meta["compute_seconds"]); parallel_s=max(float(m["compute_seconds"]) for m in metas)
values=array.array("H"); values.frombytes(merged)
grey=bytes(min(255,(v*255)//a.iterations) for v in values)
im=Image.frombytes("L",(a.width,a.height),grey).convert("P")
palette=[]
for i in range(256): palette.extend((min(255,i*3),min(255,i*2),min(255,40+i)))
im.putpalette(palette); im.save(out/"mandelbrot.png",optimize=True)
report={"engine":"MatrixFlow CPU Distributed Fractal Engine","backend":"C11 + OpenMP; CPU only; no CUDA or GPU","dimensions":[a.width,a.height],"pixels":a.width*a.height,"max_iterations":a.iterations,"tile_size":tile,"worker_count":a.workers,"serial_reference_seconds":serial_s,"distributed_compute_seconds":parallel_s,"compute_stage_speedup":serial_s/parallel_s,"serial_pixels_per_second":a.width*a.height/serial_s,"distributed_pixels_per_second":a.width*a.height/parallel_s,"serial_sha256":sha(serial),"distributed_sha256":sha(merged),"exact_match":True,"workers":metas}
(out/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
(out/"distributed.raw").write_bytes(merged)
print(json.dumps(report,indent=2,sort_keys=True))
print("PASS: distributed output is byte-for-byte identical to serial reference")
