import json, subprocess, sys, time, urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def req(url,data=None):
 r=urllib.request.Request(url,data=None if data is None else json.dumps(data).encode(),headers={} if data is None else {"Content-Type":"application/json"})
 with urllib.request.urlopen(r,timeout=3) as x:return json.loads(x.read())
def test():
 p=subprocess.Popen([sys.executable,str(ROOT/"server.py")],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
 try:
  for _ in range(30):
   try:req("http://127.0.0.1:8765/api/health");break
   except Exception:time.sleep(.2)
  s=req("http://127.0.0.1:8765/api/state");assert s["live_agents"]==0 and s["llm_agents"]==0 and s["runtime_workers"]==5 and s["mode"]=="voxel-simulation"
  req("http://127.0.0.1:8765/api/command",{"command":"build research pavilion"});time.sleep(10)
  s=req("http://127.0.0.1:8765/api/state");assert s["consensus"]["status"]=="approved",s["consensus"];assert len(s["voxels"])>0
  req("http://127.0.0.1:8765/api/command",{"command":"clear"});assert len(req("http://127.0.0.1:8765/api/state")["voxels"])==0
 finally:p.terminate();p.wait(timeout=5)
if __name__=="__main__":test();print("agent world runtime tests passed")
