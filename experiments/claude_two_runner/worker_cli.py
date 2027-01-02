#!/usr/bin/env python3
"""CLI available to Claude Code for dispatching work to Runner 2."""
import argparse,json,os,time,urllib.request
BASE=os.environ["MF_BRIDGE_URL"].rstrip("/")
TOKEN=os.environ["MF_BRIDGE_TOKEN"]
def req(path,body=None):
    data=None if body is None else json.dumps(body).encode()
    q=urllib.request.Request(BASE+path,data=data,headers={"Authorization":"Bearer "+TOKEN,"Content-Type":"application/json"})
    with urllib.request.urlopen(q,timeout=40) as r: return json.loads(r.read())
p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="op",required=True)
s=sub.add_parser("submit"); s.add_argument("--command",required=True); s.add_argument("--wait",action="store_true"); s.add_argument("--timeout",type=int,default=900)
sub.add_parser("status")
a=p.parse_args()
if a.op=="status": print(json.dumps(req("/status"),indent=2))
else:
    job=req("/submit",{"command":a.command}); print("JOB_ID="+job["id"],flush=True)
    if a.wait:
        end=time.time()+a.timeout
        while time.time()<end:
            result=req("/result/"+job["id"])
            if result.get("state")=="complete":
                print(json.dumps(result,indent=2)); raise SystemExit(result.get("exit_code",1))
            time.sleep(2)
        raise SystemExit("timed out waiting for worker")
