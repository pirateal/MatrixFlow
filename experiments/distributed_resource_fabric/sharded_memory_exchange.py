#!/usr/bin/env python3
"""Eight-node sharded-memory exchange test over GitHub Actions artifact transport."""
import argparse, hashlib, json, os, platform, time
from pathlib import Path

def payload(worker, size):
    seed=hashlib.sha256(worker.encode()).digest()
    block=(seed*2048)[:65536]
    return (block*((size+len(block)-1)//len(block)))[:size]

def prepare(a):
    data=payload(a.worker,a.size_mib*1024*1024)
    Path(a.output).write_bytes(data)
    report={"worker":a.worker,"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest(),
            "host":platform.node(),"architecture":platform.machine(),"visible_cpu_count":os.cpu_count()}
    Path(a.output+".json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))

def receive(a):
    started=time.perf_counter()
    files=sorted(Path(a.directory).glob("*.bin"))
    if len(files)!=a.expected: raise SystemExit(f"expected {a.expected} shards, found {len(files)}")
    total=0; remote=0; hashes={}
    for f in files:
        b=f.read_bytes(); total+=len(b); hashes[f.stem]=hashlib.sha256(b).hexdigest()
        if f.stem!=a.worker: remote+=len(b)
        expected=payload(f.stem,len(b))
        if b!=expected: raise SystemExit(f"integrity mismatch for {f.stem}")
    elapsed=time.perf_counter()-started
    report={"receiver":a.worker,"shards_verified":len(files),"remote_bytes_read":remote,
            "total_bytes_verified":total,"elapsed_seconds":elapsed,
            "effective_remote_read_mib_s":remote/max(elapsed,1e-9)/1048576,
            "all_integrity_checks_passed":True,"shard_sha256":hashes,
            "transport":"GitHub Actions artifact exchange (not direct peer RAM)"}
    Path(a.output).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))

p=argparse.ArgumentParser(); s=p.add_subparsers(dest="cmd",required=True)
x=s.add_parser("prepare"); x.add_argument("--worker",required=True); x.add_argument("--size-mib",type=int,default=16); x.add_argument("--output",required=True); x.set_defaults(fn=prepare)
x=s.add_parser("receive"); x.add_argument("--worker",required=True); x.add_argument("--directory",required=True); x.add_argument("--expected",type=int,default=8); x.add_argument("--output",required=True); x.set_defaults(fn=receive)
a=p.parse_args(); a.fn(a)
