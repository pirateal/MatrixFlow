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

TASK_MARKER = "<!-- MHRF_TASK -->"
TASK_OWNER = "pirateal"
TASK_COMMANDS = {
    "runner_protocol_tests": ([sys.executable, "-m", "unittest", "discover", "-s", "experiments/runner_pool", "-p", "test_worker.py", "-v"], "."),
    "network_node_unit_tests": ([sys.executable, "-m", "unittest", "discover", "-s", "experiments/network_node", "-p", "test_node.py", "-v"], "."),
    "network_node_integration": ([sys.executable, "integration_test.py"], "experiments/network_node"),
    "control_plane_unit_tests": ([sys.executable, "-m", "unittest", "-v"], "experiments/network_fabric"),
}
def parse_task(body, author_login, session_id, worker_id, now=None):
    """Accept only owner-issued, targeted, expiring tasks from the fixed allowlist."""
    if author_login != TASK_OWNER or TASK_MARKER not in body:
        return None
    try:
        task = json.loads(body.split(TASK_MARKER, 1)[1].strip())
        required = {"task_id", "session_id", "target_worker", "task_type", "expires_utc", "max_runtime_seconds"}
        if set(task) != required:
            return None
        if not isinstance(task["task_id"], str) or not task["task_id"] or len(task["task_id"]) > 64:
            return None
        if task["session_id"] != session_id or task["target_worker"] != worker_id:
            return None
        if task["task_type"] not in TASK_COMMANDS:
            return None
        limit = task["max_runtime_seconds"]
        if type(limit) is not int or not 1 <= limit <= 120:
            return None
        expires = datetime.fromisoformat(task["expires_utc"].replace("Z", "+00:00"))
        current = now or datetime.now(timezone.utc)
        if expires.tzinfo is None or expires <= current or expires > current + __import__("datetime").timedelta(hours=1):
            return None
        return task
    except (ValueError, TypeError, KeyError, AttributeError):
        return None

def task_already_reported(comments, task_id, worker_id):
    for comment in comments:
        body = comment.get("body", "")
        marker = "<!-- MHRF_TASK_RESULT -->"
        if marker not in body:
            continue
        try:
            result = json.loads(body.split(marker, 1)[1].strip())
            if result.get("task_id") == task_id and result.get("worker_id") == worker_id:
                return True
        except (ValueError, TypeError):
            continue
    return False

def execute_task(task, repo_root):
    """Run one fixed command with a hard timeout and bounded returned output."""
    command, relative_cwd = TASK_COMMANDS[task["task_type"]]
    cwd = Path(repo_root) / relative_cwd
    if not cwd.is_dir():
        return {"status": "unavailable", "exit_code": None, "stdout": "", "stderr": "task working directory missing"}
    started = time.monotonic()
    try:
        completed = subprocess.run(command, cwd=cwd, capture_output=True, text=True,
                                   timeout=task["max_runtime_seconds"], check=False)
        stdout, stderr = completed.stdout[-6000:], completed.stderr[-2000:]
        code = completed.returncode
        status = "passed" if code == 0 else "failed"
    except subprocess.TimeoutExpired as exc:
        stdout = (exc.stdout or "")[-6000:] if isinstance(exc.stdout, str) else ""
        stderr = (exc.stderr or "")[-2000:] if isinstance(exc.stderr, str) else ""
        code, status = None, "timed_out"
    except OSError as exc:
        stdout, stderr, code, status = "", str(exc)[:2000], None, "error"
    duration = round(time.monotonic() - started, 3)
    digest = hashlib.sha256((stdout + "\n" + stderr).encode()).hexdigest()
    return {"status": status, "exit_code": code, "duration_seconds": duration,
            "stdout": stdout, "stderr": stderr, "output_sha256": digest}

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
    comment_id=None; seq=0; last_publish=0; received={}; log=out/"worker-events.jsonl"; poll_count=0; api_seconds=0.0; last_metrics=time.monotonic(); processed_tasks=set()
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
            for c in peer_comments:
                task = parse_task(c.get("body", ""), c.get("user", {}).get("login", ""), session, node)
                if task and task["task_id"] not in processed_tasks and not task_already_reported(peer_comments, task["task_id"], node):
                    processed_tasks.add(task["task_id"])
                    result = execute_task(task, Path.cwd())
                    report = {"task_id": task["task_id"], "session_id": session,
                              "worker_id": node, "task_type": task["task_type"], **result,
                              "reported_utc": utc()}
                    api("POST", root+"/issues/"+str(ISSUE)+"/comments", token,
                        {"body": "<!-- MHRF_TASK_RESULT -->\\n"+json.dumps(report, sort_keys=True)})
                    emit({"event": "task_completed", "task_id": task["task_id"],
                          "task_type": task["task_type"], "status": result["status"],
                          "duration_seconds": result.get("duration_seconds")})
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
            body="<!-- MHRF_NODE run="+str(run)+" worker="+node+" -->\n"+json.dumps(final_state,sort_keys=True)
            api("PATCH","https://api.github.com/repos/"+repo+"/issues/comments/"+str(comment_id),token,{"body":body})
        except Exception as e: emit({"event":"shutdown_publish_error","error":str(e)[:400]})
    emit({"event":"finished",**summary})
if __name__=="__main__": main()
