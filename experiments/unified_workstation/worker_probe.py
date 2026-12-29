#!/usr/bin/env python3
from __future__ import annotations
import argparse, hashlib, json, os, platform, time
from pathlib import Path

def probe(worker_id: str) -> dict:
    size=32
    a=[ [((r*7+c*3)%16)-8 for c in range(size)] for r in range(size) ]
    b=[ [((r*5-c*2)%16)-8 for c in range(size)] for r in range(size) ]
    start=time.perf_counter()
    out=[[sum(a[row][k]*b[k][col] for k in range(size)) for col in range(size)] for row in range(size)]
    elapsed=time.perf_counter()-start
    raw=json.dumps(out,separators=(",",":")).encode("ascii")
    return {"protocol":"matrixflow-runner-probe-v1","worker_id":worker_id,"status":"passed",
            "machine":platform.machine(),"platform":platform.platform(),"python":platform.python_version(),
            "logical_cpus":os.cpu_count() or 1,"matrix_size":size,"multiply_accumulates":size**3,
            "checksum_sha256":hashlib.sha256(raw).hexdigest(),"elapsed_seconds":round(elapsed,6)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--worker-id",required=True)
    p.add_argument("--output-dir",default="worker-results")
    a=p.parse_args()
    if not a.worker_id.replace("-","").replace("_","").isalnum() or len(a.worker_id)>48:
        p.error("worker-id must be a short alphanumeric identifier")
    report=probe(a.worker_id)
    dest=Path(a.output_dir); dest.mkdir(parents=True,exist_ok=True)
    (dest/(a.worker_id+".json")).write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__=="__main__":
    main()
