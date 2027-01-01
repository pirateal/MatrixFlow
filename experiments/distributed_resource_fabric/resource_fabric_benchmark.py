#!/usr/bin/env python3
"""CPU-only eight-host resource-fabric qualification; standard library only."""
import argparse, hashlib, json, os, platform, statistics, sys, threading, time
from pathlib import Path

def sha_worker(buf, rounds, out, index):
    h = hashlib.sha256()
    start = time.perf_counter()
    for _ in range(rounds):
        h.update(buf)
    out[index] = (h.digest(), time.perf_counter() - start)

def run_worker(args):
    threads = max(1, min(args.threads, os.cpu_count() or 1))
    total_bytes = args.memory_mib * 1024 * 1024
    shard = total_bytes // threads
    payloads = [bytearray(((i * 17 + j) & 255 for j in range(shard))) for i in range(threads)]
    # Touch every page before timing; measure local memory read+hash throughput.
    for p in payloads:
        if p: p[::4096] = b"\x5a" * len(p[::4096])
    outputs = [None] * threads
    start = time.perf_counter()
    workers = [threading.Thread(target=sha_worker, args=(p, args.rounds, outputs, i)) for i,p in enumerate(payloads)]
    for t in workers: t.start()
    for t in workers: t.join()
    elapsed = time.perf_counter() - start
    digest = hashlib.sha256(b"".join(x[0] for x in outputs)).hexdigest()
    processed = shard * args.rounds * threads
    result = {
      "schema":"matrixflow.resource_fabric.worker.v1", "worker":args.worker,
      "host":platform.node(), "os":platform.platform(), "architecture":platform.machine(),
      "python":sys.version.split()[0], "visible_cpu_count":os.cpu_count(),
      "requested_threads":args.threads, "active_threads":threads,
      "memory_allocated_bytes":sum(len(p) for p in payloads),
      "hash_bytes_processed":processed, "elapsed_seconds":elapsed,
      "hash_throughput_mib_s":processed / max(elapsed,1e-9) / 1048576,
      "thread_elapsed_seconds":[round(x[1],6) for x in outputs],
      "result_sha256":digest, "cpu_only":True
    }
    Path(args.output).write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result))

def aggregate(args):
    rows=[json.loads(Path(p).read_text()) for p in args.inputs]
    if len(rows) != args.expected:
        raise SystemExit(f"Expected {args.expected} worker results, received {len(rows)}")
    ids=[r["worker"] for r in rows]
    if len(set(ids)) != len(ids): raise SystemExit("Duplicate worker identity")
    total_bytes=sum(r["hash_bytes_processed"] for r in rows)
    wall=max(r["elapsed_seconds"] for r in rows)
    throughput=total_bytes / max(wall,1e-9) / 1048576
    report={
      "schema":"matrixflow.resource_fabric.aggregate.v1",
      "workers":len(rows), "requested_threads_per_worker":args.threads,
      "reported_active_threads":sum(r["active_threads"] for r in rows),
      "aggregate_memory_bytes":sum(r["memory_allocated_bytes"] for r in rows),
      "aggregate_hash_bytes":total_bytes, "distributed_wall_seconds":wall,
      "aggregate_effective_mib_s":throughput,
      "worker_throughput_mib_s":[r["hash_throughput_mib_s"] for r in rows],
      "worker_elapsed_seconds":[r["elapsed_seconds"] for r in rows],
      "worker_architectures":sorted(set(r["architecture"] for r in rows)),
      "all_cpu_only":all(r["cpu_only"] for r in rows),
      "all_worker_ids_unique":len(set(ids))==len(ids),
      "worker_results":rows
    }
    Path(args.output).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({k:v for k,v in report.items() if k!="worker_results"},indent=2))

def main():
    p=argparse.ArgumentParser()
    sub=p.add_subparsers(dest="cmd",required=True)
    w=sub.add_parser("worker")
    w.add_argument("--worker",required=True); w.add_argument("--threads",type=int,default=4)
    w.add_argument("--memory-mib",type=int,default=128); w.add_argument("--rounds",type=int,default=8)
    w.add_argument("--output",default="worker.json"); w.set_defaults(fn=run_worker)
    a=sub.add_parser("aggregate")
    a.add_argument("--inputs",nargs="+",required=True); a.add_argument("--expected",type=int,default=8)
    a.add_argument("--threads",type=int,default=4); a.add_argument("--output",default="aggregate.json")
    a.set_defaults(fn=aggregate)
    args=p.parse_args(); args.fn(args)
if __name__=="__main__": main()
