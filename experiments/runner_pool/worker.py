#!/usr/bin/env python3
import argparse, base64, hashlib, json, os, platform, random, subprocess, sys, time, urllib.request
from pathlib import Path
from datetime import datetime, timezone
API="https://api.github.com"
ISSUE=526
PEERS={"ubuntu-x64","ubuntu-arm64","ubuntu-slim","windows-x64","windows-arm64","macos-arm64","macos-intel"}
def utc(): return datetime.now(timezone.utc).isoformat()
def api(method,url,token,data=None):
    raw=None if data is None else json.dumps(data).encode()
    req=urllib.request.Request(url,data=raw,method=method,headers={"Accept":"application/vnd.github+json","Authorization":"Bearer "+token,"X-GitHub-Api-Version":"2022-11-28","Content-Type":"application/json","User-Agent":"MatrixFlow-RunnerPool"})
    with urllib.request.urlopen(req,timeout=25) as r:
        b=r.read()
        return json.loads(b) if b else {}
def packet(node,seq,run):
    seed=(str(run)+node+str(seq)).encode()
    raw=b"".join(hashlib.sha256(seed+i.to_bytes(4,"big")).digest() for i in range(32))[:1024]
    return {"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest(),"base64":base64.b64encode(raw).decode()}
def valid(p):
    try:
        b=base64.b64decode(p["base64"],validate=True)
        return len(b)==p["bytes"] and hashlib.sha256(b).hexdigest()==p["sha256"]
    except Exception: return False
def parse(body):
    a=body.find("<!-- MHRF_NODE ")
    if a<0: return None
    b=body.find("-->",a)
    try: return json.loads(body[b+3:].strip())
    except Exception: return None
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--worker-id",required=True)
    p.add_argument("--duration-minutes",type=int,default=345)
    p.add_argument("--poll-seconds",type=int,default=10)
    a=p.parse_args()
    token=os.environ["GITHUB_TOKEN"]; repo=os.environ["GITHUB_REPOSITORY"]; run=os.environ["GITHUB_RUN_ID"]; session=os.getenv("MHRF_SESSION_ID",run); node=a.worker_id
    root="https://api.github.com/repos/"+repo
    comments=root+"/issues/"+str(ISSUE)+"/comments?per_page=100&sort=updated&direction=desc"
    out=Path("runner-pool-output"); out.mkdir(exist_ok=True)
    inv={"utc":utc(),"os":platform.platform(),"system":platform.system(),"machine":platform.machine(),"cpu":platform.processor(),"logical_cpus":os.cpu_count(),"runner":{k:os.getenv(k) for k in ["RUNNER_NAME","RUNNER_OS","RUNNER_ARCH","ImageOS","ImageVersion"]}}
    try:
        q=subprocess.run([sys.executable,"experiments/runner_probe/probe.py"],capture_output=True,text=True,timeout=35)
        if q.returncode==0: inv["hardware_probe"]=json.loads(q.stdout)
        else: inv["probe_error"]=q.stderr[-1000:]
    except Exception as e: inv["probe_error"]=str(e)
    (out/"inventory.json").write_text(json.dumps(inv,indent=2))
    started=time.monotonic(); deadline=started+a.duration_minutes*60
    comment_id=None; seq=0; last_publish=0; received={}; log=out/"worker-events.jsonl"; poll_count=0; api_seconds=0.0; last_metrics=time.monotonic()
    def emit(x):
        x["utc"]=utc()
        with log.open("a",encoding="utf-8") as f: f.write(json.dumps(x)+"\n")
        print(json.dumps(x),flush=True)
    while time.monotonic()<deadline:
        t=time.monotonic()
        if comment_id is None or t-last_publish>=60:
            seq+=1
            state={"run_id":run,"session_id":session,"worker_id":node,"sequence":seq,"status":"online","updated_utc":utc(),"uptime_seconds":int(t-started),"packet":packet(node,seq,run),"received":received}
            body="<!-- MHRF_NODE run="+str(run)+" worker="+node+" -->\n"+json.dumps(state,sort_keys=True)
            if comment_id is None:
                comment_id=api("POST",root+"/issues/"+str(ISSUE)+"/comments",token,{"body":body})["id"]
                emit({"event":"registered","worker":node,"comment_id":comment_id})
            else: api("PATCH","https://api.github.com/repos/"+repo+"/issues/comments/"+str(comment_id),token,{"body":body})
            last_publish=t
        try:
            poll_started=time.monotonic()
            peer_comments=api("GET",comments,token)
            api_seconds+=time.monotonic()-poll_started
            poll_count+=1
            for c in peer_comments:
                peer=parse(c.get("body",""))
                if not peer or str(peer.get("session_id",peer.get("run_id")))!=str(session): continue
                try:
                    age=(datetime.now(timezone.utc)-datetime.fromisoformat(peer["updated_utc"].replace("Z","+00:00"))).total_seconds()
                    if age>240: continue
                except Exception: continue
                pid=peer.get("worker_id")
                if peer.get("status")!="online" or not pid or pid==node or pid not in PEERS or not valid(peer.get("packet",{})): continue
                old=received.get(pid,{})
                if int(peer.get("sequence",0))>int(old.get("sequence",0)):
                    try: observed_age_ms=max(0,int((datetime.now(timezone.utc)-datetime.fromisoformat(peer["updated_utc"].replace("Z","+00:00"))).total_seconds()*1000))
                    except Exception: observed_age_ms=None
                    received[pid]={"sequence":peer["sequence"],"sha256":peer["packet"]["sha256"],"verified":True,"observed_age_ms":observed_age_ms,"observed_utc":utc()}
                    emit({"event":"peer_packet_verified","peer":pid,"sequence":peer["sequence"],"bytes":peer["packet"]["bytes"],"observed_age_ms":observed_age_ms})
        except Exception as e: emit({"event":"relay_poll_error","error":str(e)[:400]})
        if time.monotonic()-last_metrics>=60:
            emit({"event":"relay_metrics","polls_last_interval":poll_count,"mean_api_get_seconds":round(api_seconds/max(1,poll_count),4),"verified_peers":len(received)})
            poll_count=0; api_seconds=0.0; last_metrics=time.monotonic()
        time.sleep(max(5,a.poll_seconds+random.randint(0,2)))
    summary={"worker":node,"run_id":run,"session_id":session,"uptime_seconds":int(time.monotonic()-started),"peer_packets_verified":received,"expected_peers":sorted(PEERS-{node}),"all_peers_seen":PEERS-{node}<=set(received),"transport":"GitHub issue-comment relay; not direct TCP"}
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    if comment_id is not None:
        try:
            final_state={"run_id":run,"session_id":session,"worker_id":node,"sequence":seq+1,"status":"finished","updated_utc":utc(),"uptime_seconds":summary["uptime_seconds"],"packet":packet(node,seq+1,run),"received":received,"summary":summary}
            body="<!-- MHRF_NODE run="+str(run)+" worker="+node+" -->\\n"+json.dumps(final_state,sort_keys=True)
            api("PATCH","https://api.github.com/repos/"+repo+"/issues/comments/"+str(comment_id),token,{"body":body})
        except Exception as e: emit({"event":"shutdown_publish_error","error":str(e)[:400]})
    emit({"event":"finished",**summary})
if __name__=="__main__": main()
