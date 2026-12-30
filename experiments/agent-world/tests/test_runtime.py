import json, os, socket, subprocess, sys, time, urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def req(url,data=None):
 r=urllib.request.Request(url,data=None if data is None else json.dumps(data).encode(),headers={} if data is None else {"Content-Type":"application/json"})
 with urllib.request.urlopen(r,timeout=3) as x:return json.loads(x.read())
def test():
 with socket.socket() as sock:
  sock.bind(("127.0.0.1",0)); port=sock.getsockname()[1]
 env=os.environ.copy();env["MATRIXFLOW_WORLD_PORT"]=str(port)
 p=subprocess.Popen([sys.executable,str(ROOT/"server.py")],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
 base=f"http://127.0.0.1:{port}"
 try:
  state=None
  for _ in range(50):
   try: state=req(base+"/api/state");break
   except Exception: time.sleep(.2)
  assert state is not None,"server did not start"
  assert state["live_agents"]==0 and state["llm_agents"]==0 and state["runtime_workers"]==5 and state["mode"]=="voxel-simulation",state
  req(base+"/api/command",{"command":"build research pavilion"})
  time.sleep(11)
  state=req(base+"/api/state")
  assert state["consensus"]["status"]=="approved",state["consensus"]
  assert len(state["voxels"])>0,"no voxel blocks were generated"
  req(base+"/api/command",{"command":"clear"})
  assert len(req(base+"/api/state")["voxels"])==0,"clear command failed"
 finally:
  p.terminate();p.wait(timeout=5)
if __name__=="__main__":
 test();print("agent world runtime tests passed")
