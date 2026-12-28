#!/usr/bin/env python3
"""Short two-host MHRF packet exchange using the existing GitHub issue relay.
No shell execution or network forwarding: this is a bounded data-plane smoke test.
"""
import argparse, base64, hashlib, json, os, platform, random, time, urllib.request
from datetime import datetime, timezone
from pathlib import Path

API="https://api.github.com"
ISSUE=526
PEERS={"ubuntu-x64","ubuntu-arm64"}

def utc(): return datetime.now(timezone.utc).isoformat()
def api(method,url,token,data=None):
    body=None if data is None else json.dumps(data).encode()
    req=urllib.request.Request(url,data=body,method=method,headers={
        "Accept":"application/vnd.github+json","Authorization":"Bearer "+token,
        "X-GitHub-Api-Version":"2022-11-28","Content-Type":"application/json",
        "User-Agent":"MatrixFlow-TwoNode-Smoke"})
    with urllib.request.urlopen(req,timeout=15) as r:
        raw=r.read()
        return json.loads(raw) if raw else {}

def packet(node,seq,session):
    seed=(session+":"+node+":"+str(seq)).encode()
    raw=b"".join(hashlib.sha256(seed+i.to_bytes(4,"big")).digest() for i in range(8))[:256]
    return {"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest(),
            "base64":base64.b64encode(raw).decode()}

def valid(p):
    try:
        raw=base64.b64decode(p["base64"],validate=True)
        return len(raw)==p["bytes"] and hashlib.sha256(raw).hexdigest()==p["sha256"]
    except Exception: return False

def parse(body):
    start=body.find("<!-- MFN2 ")
    if start<0: return None
    end=body.find("-->",start)
    try: return json.loads(body[end+3:].strip())
    except Exception: return None

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--worker-id",required=True,choices=sorted(PEERS))
    p.add_argument("--duration-seconds",type=int,default=100)
    p.add_argument("--poll-seconds",type=int,default=5)
    a=p.parse_args()
    token=os.environ["GITHUB_TOKEN"]; repo=os.environ["GITHUB_REPOSITORY"]
    run=os.environ["GITHUB_RUN_ID"]; session=run
    root=f"{API}/repos/{repo}"; comments=f"{root}/issues/{ISSUE}/comments?per_page=100&sort=updated&direction=desc"
    out=Path("two-node-output"); out.mkdir(exist_ok=True)
    node=a.worker_id; peer=(PEERS-{node}).pop()
    inventory={"worker":node,"run_id":run,"session_id":session,"utc":utc(),
        "os":platform.platform(),"machine":platform.machine(),"cpu":platform.processor(),
        "logical_cpus":os.cpu_count()}
    (out/f"{node}-inventory.json").write_text(json.dumps(inventory,indent=2))
    comment_id=None; seq=0; seen={}; start=time.monotonic(); deadline=start+a.duration_seconds
    events=[]
    def emit(event,**fields):
        row={"utc":utc(),"worker":node,"event":event,**fields}; events.append(row); print(json.dumps(row),flush=True)
    while time.monotonic()<deadline:
        seq+=1
        state={"run_id":run,"session_id":session,"worker_id":node,"sequence":seq,
               "updated_utc":utc(),"inventory":inventory,"packet":packet(node,seq,session),
               "received":seen}
        body=f"<!-- MFN2 run={run} worker={node} -->\n"+json.dumps(state,sort_keys=True)
        if comment_id is None:
            result=api("POST",root+f"/issues/{ISSUE}/comments",token,{"body":body})
            comment_id=result["id"]; emit("registered",comment_id=comment_id)
        else:
            api("PATCH",f"{root}/issues/comments/{comment_id}",token,{"body":body})
        try:
            for c in api("GET",comments,token):
                other=parse(c.get("body",""))
                if not other or str(other.get("session_id"))!=str(session): continue
                if other.get("worker_id")!=peer or not valid(other.get("packet",{})): continue
                age=(datetime.now(timezone.utc)-datetime.fromisoformat(
                    other["updated_utc"].replace("Z","+00:00"))).total_seconds()
                if age>30: continue
                if int(other.get("sequence",0))>int(seen.get("sequence",0)):
                    seen={"sequence":other["sequence"],"bytes":other["packet"]["bytes"],
                          "sha256":other["packet"]["sha256"],"verified":True}
                    emit("peer_packet_verified",peer=peer,sequence=seen["sequence"],
                         bytes=seen["bytes"],sha256=seen["sha256"])
        except Exception as e:
            emit("relay_error",error=str(e)[:300])
        time.sleep(a.poll_seconds+random.random())
    summary={"worker":node,"peer":peer,"run_id":run,"session_id":session,
        "duration_seconds":round(time.monotonic()-start,2),"peer_verified":bool(seen),
        "received":seen,"transport":"GitHub issue-comment API relay",
        "direct_tcp_tested":False}
    (out/f"{node}-summary.json").write_text(json.dumps(summary,indent=2))
    (out/f"{node}-events.jsonl").write_text("\n".join(json.dumps(x) for x in events)+"\n")
    emit("finished",**summary)
    if not seen: raise SystemExit("peer packet not verified before timeout")

if __name__=="__main__": main()
