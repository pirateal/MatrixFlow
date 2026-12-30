#!/usr/bin/env python3
"""Measure payload-size and stream-concurrency limits through MatrixFlow node tunnels."""
from __future__ import annotations
import argparse, concurrent.futures, hashlib, http.client, json, pathlib, statistics, threading, time, urllib.parse

SIZES = [64, 1024, 16384, 65536, 262144, 1048576, 4194304]
STREAMS = [1, 2, 4]
REPEATS = 2
# Bound aggregate relay load across all seven workers; per-node pools alone
# otherwise allow 7 x 8 = 56 simultaneous TCP streams.
GLOBAL_CONNECTION_LIMIT = 12
CONNECTION_LIMIT = threading.BoundedSemaphore(GLOBAL_CONNECTION_LIMIT)
BLOCK = bytes((i * 29 + 7) & 255 for i in range(65536))

def payload(length: int) -> bytes:
    return (BLOCK * ((length + len(BLOCK) - 1) // len(BLOCK)))[:length]

def one_transfer(node, size, direction):
    data = payload(size) if direction == "put" else None
    digest = hashlib.sha256(data).hexdigest() if data is not None else None
    u = urllib.parse.urlsplit(node["url"])
    # Acquire before opening the socket so queued tasks do not create idle
    # connections that consume relay state while waiting for a slot.
    with CONNECTION_LIMIT:
        return _one_transfer_limited(node, size, direction, data, digest, u)

def _one_transfer_limited(node, size, direction, data, digest, u):
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=180)
    try:
        headers = {"Authorization": "Bearer " + node["token"]}
        if data is not None:
            headers.update({"Content-Type":"application/octet-stream","Content-Length":str(size),"X-Content-SHA256":digest})
            path, method = "/v1/ingest", "PUT"
        else:
            path, method = f"/v1/stream/{size}", "GET"
        start=time.perf_counter()
        conn.request(method,u.path.rstrip("/")+path,body=data,headers=headers)
        response=conn.getresponse()
        if response.status != 200: raise RuntimeError(f"{method} HTTP {response.status}")
        if data is not None:
            obj=json.loads(response.read())
            if obj.get("sha256") != digest or obj.get("bytes") != size: raise RuntimeError("ingest checksum/length mismatch")
        else:
            got=hashlib.sha256(); count=0
            expected=response.getheader("X-Content-SHA256")
            while True:
                chunk=response.read(1024*1024)
                if not chunk: break
                got.update(chunk); count+=len(chunk)
            if count != size or got.hexdigest()!=expected: raise RuntimeError("stream checksum/length mismatch")
        return time.perf_counter()-start
    finally:
        conn.close()

def measure(node, size, streams, direction):
    durations=[]; walls=[]
    for _ in range(REPEATS):
        start=time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=streams) as pool:
            durations=list(pool.map(lambda _: one_transfer(node,size,direction),range(streams)))
        walls.append(time.perf_counter()-start)
    wall=statistics.median(walls)
    total_mib=size*streams/(1024*1024)
    ordered=sorted(durations)
    return {"payload_bytes_per_stream":size,"streams":streams,"repeats":REPEATS,
            "median_wall_seconds":round(wall,6),"aggregate_mib_s":round(total_mib/wall,3),
            "median_stream_seconds":round(statistics.median(durations),6),
            "p95_stream_seconds":round(ordered[min(len(ordered)-1,int(len(ordered)*0.95))],6),
            "checksum_verified":True}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--nodes-json",required=True)
    ap.add_argument("--output",default="network-fabric-results.json")
    args=ap.parse_args()
    nodes=json.loads(pathlib.Path(args.nodes_json).read_text())
    report={"format":"matrixflow-network-fabric-probe-v1",
            "topology":"controller-to-seven-workers via authenticated Pinggy/Chisel reverse tunnels; controller-local node excluded",
            "payload_sizes_bytes":SIZES,"stream_counts":STREAMS,"repeats":REPEATS,"global_connection_limit":GLOBAL_CONNECTION_LIMIT,"nodes":[]}
    failures=[]
    def run_node(item):
        index,node=item
        nr={"node":index,"host":urllib.parse.urlsplit(node["url"]).hostname,"tests":[]}
        node_failures=[]
        for size in SIZES:
            for streams in STREAMS:
                row={"size_bytes":size,"streams":streams}
                for direction in ("put","get"):
                    try: row[direction]=measure(node,size,streams,direction)
                    except Exception as exc:
                        row[direction]={"status":"FAIL","error":f"{type(exc).__name__}: {exc}"}
                        node_failures.append({"node":index,"size":size,"streams":streams,"direction":direction,"error":str(exc)})
                nr["tests"].append(row)
        nr["status"]="FAIL" if node_failures else "PASS"
        print(json.dumps({"node":index,"status":nr["status"],"completed_cases":len(nr["tests"])}),flush=True)
        return nr,node_failures
    # Exercise all worker tunnels at the same time; serial sweeps outlived the
    # original 5-minute worker keepalive and measured dead services instead.
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(7,len(nodes))) as pool:
        completed=list(pool.map(run_node,enumerate(nodes)))
    report["nodes"]=[item[0] for item in completed]
    failures=[failure for item in completed for failure in item[1]]
    report["failures"]=failures
    pathlib.Path(args.output).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"output":args.output,"failure_count":len(failures)}),flush=True)
    if failures: raise SystemExit(1)

if __name__=="__main__": main()
