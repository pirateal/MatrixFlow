#!/usr/bin/env python3
"""Separate local cache/memory bandwidth from tunneled shard HTTP throughput."""
from __future__ import annotations
import argparse, hashlib, http.client, json, os, pathlib, platform, random, shutil, subprocess, tempfile, time, urllib.parse

C_SOURCE = r"""
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
static double now(void){struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec/1e9;}
int main(int argc,char**argv){
  size_t n=(size_t)strtoull(argv[1],0,10); int rounds=atoi(argv[2]);
  uint64_t *p=0; if(posix_memalign((void**)&p,64,n)) return 2;
  size_t words=n/8; for(size_t i=0;i<words;i++) p[i]=(uint64_t)i*0x9e3779b97f4a7c15ULL;
  uint64_t s0=0,s1=0,s2=0,s3=0,s4=0,s5=0,s6=0,s7=0; double t0=now();
  for(int r=0;r<rounds;r++) {
    size_t i=0;
    for(;i+7<words;i+=8) {
      s0+=p[i]; s1+=p[i+1]; s2+=p[i+2]; s3+=p[i+3];
      s4+=p[i+4]; s5+=p[i+5]; s6+=p[i+6]; s7+=p[i+7];
    }
    for(;i<words;i++) s0+=p[i];
  }
  uint64_t sum=s0+s1+s2+s3+s4+s5+s6+s7;
  double elapsed=now()-t0;
  printf("{\"bytes\":%zu,\"rounds\":%d,\"seconds\":%.9f,\"read_mib_s\":%.2f,\"checksum\":%llu}\n",
    n,rounds,elapsed,((double)n*rounds/1048576.0)/elapsed,(unsigned long long)sum);
  free(p); return 0;
}
"""

def cache_inventory():
    rows=[]
    root=pathlib.Path("/sys/devices/system/cpu/cpu0/cache")
    for p in sorted(root.glob("index*")):
        try:
            rows.append({"level":int((p/"level").read_text()),"type":(p/"type").read_text().strip(),
                         "size":(p/"size").read_text().strip(),"line_size_bytes":int((p/"coherency_line_size").read_text())})
        except (OSError,ValueError): pass
    return rows

def local_cache_probe():
    cc=shutil.which("cc") or shutil.which("gcc")
    if not cc: raise RuntimeError("C compiler unavailable; cannot run low-overhead cache probe")
    with tempfile.TemporaryDirectory(prefix="mf-cache-probe-") as td:
        src=pathlib.Path(td)/"probe.c"; exe=pathlib.Path(td)/"probe"
        src.write_text(C_SOURCE)
        subprocess.run([cc,"-O3","-march=native",str(src),"-o",str(exe)],check=True,capture_output=True,text=True)
        sizes=[32*1024,256*1024,1024*1024,4*1024*1024,16*1024*1024,32*1024*1024,64*1024*1024,128*1024*1024,256*1024*1024,512*1024*1024]
        results=[]
        for size in sizes:
            rounds=max(2,min(256,(512*1024*1024)//size))
            p=subprocess.run([str(exe),str(size),str(rounds)],check=True,capture_output=True,text=True)
            results.append(json.loads(p.stdout))
    return {"cpu":platform.processor(),"architecture":platform.machine(),"cache_topology":cache_inventory(),
            "working_set_read_tests":results,
            "method":"C -O3 native sequential reads; working-set sizes sweep cache hierarchy into DRAM; results are read-stream bandwidth, not application throughput"}

def remote_probe(nodes):
    from concurrent.futures import ThreadPoolExecutor
    all_results=[]
    for index,node in enumerate(nodes):
        parsed=urllib.parse.urlsplit(node["url"].rstrip("/"))
        base=parsed.path.rstrip("/")
        node_result={"node":index,"url_host":parsed.hostname,"concurrency_tests":[]}
        for streams in (1,2,4,8):
            keys=[f"matrixflow-bench/network-probe/{os.urandom(12).hex()}.bin" for _ in range(streams)]
            payloads=[os.urandom(1024*1024) for _ in range(streams)]
            def one_put(i):
                conn=http.client.HTTPConnection(parsed.hostname,parsed.port or 80,timeout=90)
                try:
                    headers={"Authorization":"Bearer "+node["token"],"Content-Type":"application/octet-stream",
                             "X-Content-SHA256":hashlib.sha256(payloads[i]).hexdigest()}
                    t=time.perf_counter()
                    conn.request("PUT",base+"/v1/shards/"+keys[i],body=payloads[i],headers=headers)
                    response=conn.getresponse(); body=response.read()
                    elapsed=time.perf_counter()-t
                    if response.status<200 or response.status>=300: raise RuntimeError(f"PUT HTTP {response.status}: {body[:200]!r}")
                    return elapsed
                finally: conn.close()
            def one_get(i):
                conn=http.client.HTTPConnection(parsed.hostname,parsed.port or 80,timeout=90)
                try:
                    t=time.perf_counter()
                    conn.request("GET",base+"/v1/shards/"+keys[i],headers={"Authorization":"Bearer "+node["token"]})
                    response=conn.getresponse(); restored=response.read()
                    elapsed=time.perf_counter()-t
                    if response.status<200 or response.status>=300: raise RuntimeError(f"GET HTTP {response.status}: {restored[:200]!r}")
                    if hashlib.sha256(restored).digest()!=hashlib.sha256(payloads[i]).digest(): raise RuntimeError("SHA-256 mismatch")
                    return elapsed
                finally: conn.close()
            try:
                t=time.perf_counter()
                with ThreadPoolExecutor(max_workers=streams) as pool: put_times=list(pool.map(one_put,range(streams)))
                put_wall=time.perf_counter()-t
                t=time.perf_counter()
                with ThreadPoolExecutor(max_workers=streams) as pool: get_times=list(pool.map(one_get,range(streams)))
                get_wall=time.perf_counter()-t
                mib=streams
                node_result["concurrency_tests"].append({
                    "streams":streams,"bytes_per_stream":1048576,
                    "put_wall_seconds":round(put_wall,5),"get_wall_seconds":round(get_wall,5),
                    "aggregate_put_mib_s":round(mib/put_wall,2),
                    "aggregate_get_mib_s":round(mib/get_wall,2),
                    "sha256_verified":True,"status":"PASS"
                })
            except Exception as exc:
                node_result["concurrency_tests"].append({"streams":streams,"status":"FAIL","error":f"{type(exc).__name__}: {exc}"})
                node_result["status"]="FAIL"
                break
        if node_result.get("status")!="FAIL": node_result["status"]="PASS"
        all_results.append(node_result)
    return all_results

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--node",type=int,default=-1)
    ap.add_argument("--nodes-json")
    ap.add_argument("--output",default="cache-network-probe.json")
    args=ap.parse_args()
    result={"format":"matrixflow-cache-network-probe-v1","runner_node":args.node,
            "local_cache":local_cache_probe()}
    if args.nodes_json:
        result["tunneled_network"]=remote_probe(json.loads(pathlib.Path(args.nodes_json).read_text()))
    pathlib.Path(args.output).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)
    if any(x.get("status")!="PASS" for x in result.get("tunneled_network",[])): raise SystemExit(1)

if __name__=="__main__": main()
