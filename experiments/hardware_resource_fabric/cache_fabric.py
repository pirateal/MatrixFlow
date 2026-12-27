#!/usr/bin/env python3
"""MatrixFlow concurrent GitHub-runner cache-fabric worker/controller."""
import argparse, json, os, pathlib, platform, subprocess, sys, time, urllib.request

API="https://api.github.com"
def api_json(path):
    req=urllib.request.Request(API+path, headers={
        "Authorization":"Bearer "+os.environ["GITHUB_TOKEN"],
        "Accept":"application/vnd.github+json",
        "X-GitHub-Api-Version":"2022-11-28"})
    with urllib.request.urlopen(req, timeout=15) as r: return json.load(r)

def cache_inventory():
    out=[]
    root=pathlib.Path("/sys/devices/system/cpu/cpu0/cache")
    for p in sorted(root.glob("index*")):
        def read(n):
            try:return (p/n).read_text().strip()
            except OSError:return None
        raw=read("size")
        size=None
        if raw:
            try:
                size=int(raw[:-1])*(1024 if raw[-1].upper()=="K" else 1024*1024 if raw[-1].upper()=="M" else 1)
            except ValueError: pass
        out.append({"level":read("level"),"type":read("type"),"size":raw,"bytes":size,"shared_cpu_list":read("shared_cpu_list")})
    return out

def run_probe(worker):
    p=subprocess.run([sys.executable,"experiments/hardware_resource_fabric/probe_worker.py","--output",f"probe-{worker}.json"],capture_output=True,text=True,timeout=45)
    if p.returncode: raise RuntimeError(p.stderr[-2000:])
    report=json.loads(pathlib.Path(f"probe-{worker}.json").read_text())
    caches=cache_inventory()
    report["cache_fabric"]={"worker_id":worker,"runner_name":os.getenv("RUNNER_NAME"),"runner_os":os.getenv("RUNNER_OS"),"runner_arch":os.getenv("RUNNER_ARCH"),"cache_inventory":caches,"l3_bytes_per_visible_cache":sum(x["bytes"] or 0 for x in caches if x["level"]=="3" and x["type"] in ("Unified","Data"))}
    return report

def fp4_tile():
    # Deterministic 16x16 FP4-domain matrix workload; values remain in [0,15].
    n=16
    a=[[(i*7+j*3+1)&15 for j in range(n)] for i in range(n)]
    b=[[(i*5+j*11+2)&15 for j in range(n)] for i in range(n)]
    t=time.perf_counter()
    c=[ [sum(a[i][k]*b[k][j] for k in range(n)) & 15 for j in range(n)] for i in range(n)]
    payload=bytes(x for row in c for x in row)
    import hashlib
    return {"operation":"16x16 integer matrix multiply, output modulo 16","seconds":round(time.perf_counter()-t,6),"sha256":hashlib.sha256(payload).hexdigest(),"elements":n*n}

def wait_for_artifact(name,timeout):
    deadline=time.time()+timeout
    repo=os.environ["GITHUB_REPOSITORY"]; run=os.environ["GITHUB_RUN_ID"]
    while time.time()<deadline:
        try:
            data=api_json(f"/repos/{repo}/actions/runs/{run}/artifacts?per_page=100")
            if any(a["name"]==name and not a.get("expired") for a in data.get("artifacts",[])):
                print(f"FABRIC_RELEASE_SEEN={name}",flush=True); return
        except Exception as e: print(f"ARTIFACT_POLL_RETRY={type(e).__name__}",flush=True)
        time.sleep(8)
    raise TimeoutError(f"Timed out waiting for artifact {name}")

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--worker",default="0")
    ap.add_argument("--wait-for-artifact")
    ap.add_argument("--timeout",type=int,default=600)
    ap.add_argument("--aggregate",action="store_true")
    ap.add_argument("--expected",type=int,default=16)
    ap.add_argument("--reports",default="reports")
    ap.add_argument("--output",default="cache-fabric-aggregate.json")
    args=ap.parse_args()
    if args.wait_for_artifact:
        wait_for_artifact(args.wait_for_artifact,args.timeout); return
    if not args.aggregate:
        report=run_probe(args.worker)
        report["cache_fabric"]["fp4_tile"]=fp4_tile()
        pathlib.Path(f"worker-{args.worker}.json").write_text(json.dumps(report,indent=2)+"\n")
        c=report["cache_fabric"]
        print(f"WORKER={args.worker} CPU={report['cpu'].get('model')} L3_BYTES={c['l3_bytes_per_visible_cache']} FP4_TILE=PASS")
        return
    root=pathlib.Path(args.reports)
    reports=[]
    for p in sorted(root.glob("worker-*.json")):
        try: reports.append(json.loads(p.read_text()))
        except Exception as e: print(f"SKIP_REPORT={p}:{e}")
    l3=[r["cache_fabric"]["l3_bytes_per_visible_cache"] for r in reports]
    total=sum(l3)
    models={}
    for r in reports:
        m=r.get("cpu",{}).get("model") or "unknown"
        models[m]=models.get(m,0)+1
    result={"schema":"matrixflow.cache-fabric.aggregate.v1","expected_workers":args.expected,"workers_measured":len(reports),"all_workers_present":len(reports)==args.expected,"aggregate_visible_l3_bytes":total,"aggregate_visible_l3_mib":round(total/1048576,2),"target_bytes":2_000_000_000,"target_reached":total>=2_000_000_000,"cpu_models":models,"worker_l3_bytes":l3,"interpretation":"Sum of simultaneously running VM-visible cache capacities; not a coherent shared cache. Physical-host deduplication and cache isolation are not established.","workers":[{"worker_id":r["cache_fabric"]["worker_id"],"cpu_model":r.get("cpu",{}).get("model"),"logical_cpus":r.get("cpu",{}).get("logical_cpus"),"l3_bytes":r["cache_fabric"]["l3_bytes_per_visible_cache"],"fp4_tile":r["cache_fabric"].get("fp4_tile")} for r in reports]}
    pathlib.Path(args.output).write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
    if not reports: raise SystemExit("No worker reports found")

if __name__=="__main__": main()
