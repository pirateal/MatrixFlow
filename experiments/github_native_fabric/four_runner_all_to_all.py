import argparse, hashlib, json, os, pathlib, time, urllib.request
ROLES="abcd"; PROTO="MF-GITHUB-ALLTOALL-v1"
def stream(n,s,r):
    seed=("MatrixFlow:"+s+":"+r).encode(); out=bytearray()
    for i in range((n+31)//32): out.extend(hashlib.sha256(seed+i.to_bytes(8,"big")).digest())
    return bytes(out[:n])
def wait(role,timeout):
    names={"mf-4w-"+r for r in ROLES if r!=role}; token=os.environ["GITHUB_TOKEN"]
    repo=os.environ["GITHUB_REPOSITORY"]; run=os.environ["GITHUB_RUN_ID"]
    url=f"https://api.github.com/repos/{repo}/actions/runs/{run}/artifacts?per_page=100"
    end=time.monotonic()+timeout; start=time.perf_counter(); polls=0
    while time.monotonic()<end:
        req=urllib.request.Request(url,headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"})
        with urllib.request.urlopen(req,timeout=20) as x: items=json.load(x).get("artifacts",[])
        polls+=1; have={x["name"] for x in items if not x.get("expired")}
        if names<=have:
            print(f"PEER_DISCOVERY_COMPLETE count=3 seconds={time.perf_counter()-start:.6f} polls={polls}"); return
        time.sleep(2)
    raise TimeoutError("Missing peer artifacts: "+str(sorted(names-have)))
def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="cmd",required=True)
    q=sub.add_parser("prepare"); q.add_argument("--role",choices=list(ROLES),required=True); q.add_argument("--size-mib",type=int,required=True); q.add_argument("--out",default="out")
    q=sub.add_parser("wait"); q.add_argument("--role",choices=list(ROLES),required=True); q.add_argument("--timeout",type=int,default=300)
    q=sub.add_parser("verify"); q.add_argument("--role",choices=list(ROLES),required=True); q.add_argument("--size-mib",type=int,required=True); q.add_argument("--inbound",default="inbound")
    a=p.parse_args()
    if a.cmd=="wait": wait(a.role,a.timeout); return
    if a.cmd=="prepare":
        if not 1<=a.size_mib<=64: raise SystemExit("size-mib must be 1..64")
        n=a.size_mib*1048576; d=pathlib.Path(a.out); d.mkdir(parents=True,exist_ok=True); m={"protocol":PROTO,"sender":a.role,"messages":{}}
        gen=hash_t=0.0
        for r in ROLES:
            if r==a.role: continue
            t=time.perf_counter(); data=stream(n,a.role,r); gen+=time.perf_counter()-t
            t=time.perf_counter(); h=hashlib.sha256(data).hexdigest(); hash_t+=time.perf_counter()-t
            fn="to-"+r+".bin"; (d/fn).write_bytes(data); m["messages"][r]={"file":fn,"bytes":n,"sha256":h}
        (d/"manifest.json").write_text(json.dumps(m,indent=2))
        print(f"PAYLOADS_READY role={a.role} peers=3 bytes_per_edge={n} publish_raw_bytes={n*3} generation_seconds={gen:.6f} sha256_seconds={hash_t:.6f}"); return
    n=a.size_mib*1048576; base=pathlib.Path(a.inbound); read_t=hash_t=0.0
    for s in ROLES:
        if s==a.role: continue
        d=base/("mf-4w-"+s); m=json.loads((d/"manifest.json").read_text())
        if m.get("protocol")!=PROTO or m.get("sender")!=s: raise SystemExit("Invalid sender manifest "+s)
        e=m["messages"].get(a.role)
        if not e or e["bytes"]!=n: raise SystemExit("Missing/wrong-size edge "+s+"->"+a.role)
        t=time.perf_counter(); data=(d/e["file"]).read_bytes(); read_t+=time.perf_counter()-t
        t=time.perf_counter(); h=hashlib.sha256(data).hexdigest(); hash_t+=time.perf_counter()-t
        if len(data)!=n or h!=e["sha256"] or data!=stream(n,s,a.role): raise SystemExit("Integrity failure "+s+"->"+a.role)
        print(f"ALL_TO_ALL_EDGE_VERIFIED sender={s} receiver={a.role} bytes={n} sha256={h}")
    print(f"RECEIVER_VERIFIED role={a.role} inbound_edges=3 aggregate_bytes={n*3} read_seconds={read_t:.6f} sha256_seconds={hash_t:.6f}")
if __name__=="__main__": main()
