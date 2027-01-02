#!/usr/bin/env python3
"""Worker agent: polls the controller and executes bounded tasks in its sandbox."""
import json, os, subprocess, time, urllib.request, urllib.error
BASE=os.environ["MF_BRIDGE_URL"].rstrip("/")
TOKEN=os.environ["MF_BRIDGE_TOKEN"]
ROOT=os.path.abspath(os.environ.get("MF_WORKER_ROOT","worker-workspace"))
os.makedirs(ROOT,exist_ok=True)
def request(path, body=None, timeout=30):
    data=None if body is None else json.dumps(body).encode()
    req=urllib.request.Request(BASE+path,data=data,headers={"Authorization":"Bearer "+TOKEN,"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=timeout) as r: return json.loads(r.read())
print("worker online",flush=True)
while True:
    try:
        item=request("/worker/poll",timeout=25).get("task")
        if not item: continue
        jid=item["id"]; command=item["command"]
        print("executing",jid,flush=True)
        try:
            p=subprocess.run(command,shell=True,cwd=ROOT,text=True,capture_output=True,timeout=900,
                             env={**os.environ,"CUDA_VISIBLE_DEVICES":"","OMP_NUM_THREADS":"2"})
            result={"exit_code":p.returncode,"stdout":p.stdout,"stderr":p.stderr}
        except subprocess.TimeoutExpired as e:
            result={"exit_code":124,"stdout":str(e.stdout or ""),"stderr":"worker command timed out"}
        request("/worker/result/"+jid,result,timeout=30)
    except Exception as e:
        print("worker retry:",repr(e),flush=True); time.sleep(3)
