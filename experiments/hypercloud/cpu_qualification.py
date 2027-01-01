#!/usr/bin/env python3
"""Deterministic CPU qualification workloads for Hypercloud runner workers."""
from __future__ import annotations
import hashlib, json, os, platform, time
from pathlib import Path

def fp4():
    n=65536; a=[(i*7+3)&15 for i in range(n)]; b=[(i*11+5)&15 for i in range(n)]
    out=[(x+y)&15 for x,y in zip(a,b)]
    packed=bytes((out[i]<<4)|(out[i+1] if i+1<n else 0) for i in range(0,n,2))
    return {"cells":n,"sha256":hashlib.sha256(packed).hexdigest()}
def gemm():
    n=72; a=[[((i*13+j*7)%19)-9 for j in range(n)] for i in range(n)]
    b=[[((i*5+j*11)%17)-8 for j in range(n)] for i in range(n)]
    c=[[0]*n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            aik=a[i][k]
            for j in range(n): c[i][j]+=aik*b[k][j]
    digest=hashlib.sha256(b"".join(int(v).to_bytes(4,"little",signed=True) for row in c for v in row)).hexdigest()
    return {"dimension":n,"int32_ops":2*n*n*n,"sha256":digest}
def mandelbrot():
    w=h=320; limit=100; total=0; buf=bytearray()
    for y in range(h):
        cy=(y-h/2)*3.0/h
        for x in range(w):
            cx=(x-w/2)*3.5/w; zx=zy=0.0; k=0
            while zx*zx+zy*zy<=4.0 and k<limit:
                zx,zy=zx*zx-zy*zy+cx,2*zx*zy+cy; k+=1
            total+=k; buf.append(k&255)
    return {"width":w,"height":h,"iterations":limit,"pixel_iterations":total,"sha256":hashlib.sha256(buf).hexdigest()}
def sha():
    block=bytes((i*31+17)&255 for i in range(1024*1024)); h=hashlib.sha256()
    for _ in range(64): h.update(block)
    return {"bytes":64*1024*1024,"sha256":h.hexdigest()}
def memory():
    data=bytearray((i*17+9)&255 for i in range(32*1024*1024)); checksum=0
    for _ in range(3): checksum=(checksum+sum(data))&0xffffffffffffffff
    return {"working_set_bytes":len(data),"passes":3,"checksum":checksum}

results={}
for name,fn in [("fp4",fp4),("int32_gemm",gemm),("mandelbrot",mandelbrot),("sha256_64mib",sha),("memory_32mib",memory)]:
    start=time.perf_counter(); value=fn(); elapsed=time.perf_counter()-start
    metrics={}
    if name=="fp4": metrics={"cells_per_second":value["cells"]/elapsed}
    elif name=="int32_gemm": metrics={"ops_per_second":value["int32_ops"]/elapsed}
    elif name=="mandelbrot": metrics={"pixels_per_second":value["width"]*value["height"]/elapsed}
    elif name=="sha256_64mib": metrics={"mib_per_second":64/elapsed}
    elif name=="memory_32mib": metrics={"bytes_per_second":value["working_set_bytes"]*value["passes"]/elapsed}
    results[name]={"elapsed_seconds":elapsed,**value,**metrics}
inventory={"architecture":platform.machine(),"platform":platform.platform(),"logical_cpus":os.cpu_count()}
try:
    inventory["cpu_model"]=next((line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.lower().startswith("model name")), "unknown")
except Exception: inventory["cpu_model"]="unknown"
out={"schema":"matrixflow-hypercloud-cpu-qualification-v1","worker_id":os.environ.get("MATRIXFLOW_WORKER_ID","runner"),"inventory":inventory,"workloads":results}
Path(os.environ.get("OUTPUT_JSON","hypercloud-benchmark.json")).write_text(json.dumps(out,indent=2,sort_keys=True)+"\n")
print(json.dumps(out,sort_keys=True))
