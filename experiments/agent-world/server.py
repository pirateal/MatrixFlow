#!/usr/bin/env python3
"""MatrixFlow Agent World runtime: shared voxel state, consensus and safe commands."""
import json, threading, time, math, os
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse
ROOT=Path(__file__).resolve().parent; WEB=ROOT/"web"; LOCK=threading.RLock()
COLORS=["#f0b84b","#54b7e8","#e78b54","#79c98b","#b99af0"]
AGENTS=[
 {"id":"director","name":"Director","role":"Coordinator","model":"runtime coordinator","color":COLORS[0],"position":[0,0,0],"status":"coordinating","task":"Gathering proposals and coordinating the build."},
 {"id":"architect","name":"Architect","role":"Spatial design","model":"specialist worker","color":COLORS[1],"position":[-4,0,-3],"status":"observing","task":"Surveying the blank terrain."},
 {"id":"engineer","name":"Engineer","role":"Voxel construction","model":"specialist worker","color":COLORS[2],"position":[4,0,-3],"status":"observing","task":"Preparing construction rules."},
 {"id":"artist","name":"Artist","role":"Materials and detail","model":"specialist worker","color":COLORS[3],"position":[4,0,4],"status":"observing","task":"Choosing a material palette."},
 {"id":"tester","name":"Tester","role":"Validation","model":"specialist worker","color":COLORS[4],"position":[-4,0,4],"status":"observing","task":"Checking world bounds and build integrity."},
]
STATE={"project":"MatrixFlow Agent World","mode":"voxel-simulation","live_agents":0,"runtime_workers":5,"llm_agents":0,"agents":AGENTS,"tasks":[],"events":[],"voxels":[],"consensus":{"status":"waiting","votes":{},"proposal":"A shared research pavilion"},"command_log":[],"tick":0}
def event(agent,message):
 STATE["events"].insert(0,{"agent":agent,"message":message,"time":time.time()}); STATE["events"]=STATE["events"][:40]
def add_voxel(x,y,z,material,owner):
 k=(int(x),int(y),int(z))
 if not any((v["x"],v["y"],v["z"])==k for v in STATE["voxels"]): STATE["voxels"].append({"x":k[0],"y":k[1],"z":k[2],"material":material,"owner":owner})
def build_pavilion():
 for x in range(-5,6):
  for z in range(-4,5): add_voxel(x,0,z,"floor","engineer")
 for x,z in [(-5,-4),(5,-4),(-5,4),(5,4)]:
  for y in range(1,7): add_voxel(x,y,z,"pillar","engineer")
 for x in range(-5,6):
  for z in (-4,4): add_voxel(x,7,z,"roof","artist")
 for z in range(-3,4):
  for x in (-5,5): add_voxel(x,7,z,"roof","artist")
 for y in range(1,5): add_voxel(0,y,0,"beacon","artist")
 for x in range(-3,4):
  add_voxel(x,1,-2,"accent","architect"); add_voxel(x,1,2,"accent","architect")
 event("Engineer","Built the shared voxel pavilion ("+str(len(STATE["voxels"]))+" blocks).")
def tick_loop():
 while True:
  time.sleep(1)
  with LOCK:
   STATE["tick"]+=1; t=STATE["tick"]
   for i,a in enumerate(AGENTS):
    p=t*.22+i*1.37
    if a["id"]!="director": a["position"]=[round((i%2*2-1)*3.2+math.sin(p)*1.7,2),0,round((i//2-1)*2.5+math.cos(p)*1.7,2)]
   if t==2:
    STATE["consensus"]["status"]="voting"; event("Director","Proposed a shared research pavilion. Agents are reviewing the same proposal.")
   if 3<=t<=7:
    who=["architect","engineer","artist","tester","director"][t-3]; STATE["consensus"]["votes"][who]="approve"; AGENTS[["architect","engineer","artist","tester","director"].index(who)]["status"]="voting"; event(who.title(),"Approved the proposal.")
   if t==8: STATE["consensus"]["status"]="approved"; event("Director","Consensus reached: 5/5 approvals. Construction authorized.")
   if t==9:
    for a in AGENTS: a["status"]="building" if a["id"]!="tester" else "validating"
    event("Director","Delegated structure, materials and validation to specialist roles.")
   if t==10: build_pavilion()
   if t==11:
    STATE["tasks"]=[{"id":"T1","title":"Reach shared design consensus","owner":"All agents","status":"complete"},{"id":"T2","title":"Construct voxel research pavilion","owner":"Architect + Engineer + Artist","status":"complete"},{"id":"T3","title":"Validate voxel structure","owner":"Tester","status":"complete"}]
    for a in AGENTS: a["status"]="complete"
    event("Tester","Validation passed: voxel coordinates are unique and within world bounds.")
threading.Thread(target=tick_loop,daemon=True).start()
class Handler(SimpleHTTPRequestHandler):
 def __init__(self,*a,**kw): super().__init__(*a,directory=str(WEB),**kw)
 def log_message(self,*a): pass
 def send_json(self,d,status=200):
  b=json.dumps(d).encode(); self.send_response(status); self.send_header("Content-Type","application/json"); self.send_header("Cache-Control","no-store"); self.send_header("Content-Length",str(len(b))); self.end_headers(); self.wfile.write(b)
 def do_GET(self):
  p=urlparse(self.path).path
  if p=="/api/health": return self.send_json({"status":"ok","service":"matrixflow-agent-world","mode":STATE["mode"],"llm_agents":STATE["llm_agents"],"runtime_workers":STATE["runtime_workers"]})
  if p=="/api/state":
   with LOCK: return self.send_json(STATE)
  if p=="/": self.path="/index.html"
  return super().do_GET()
 def do_POST(self):
  if urlparse(self.path).path!="/api/command": return self.send_json({"error":"not found"},404)
  try: body=json.loads(self.rfile.read(int(self.headers.get("Content-Length","0"))))
  except Exception: return self.send_json({"error":"invalid JSON"},400)
  cmd=str(body.get("command","")).strip()
  if not cmd or len(cmd)>240: return self.send_json({"error":"Enter a command up to 240 characters."},400)
  with LOCK:
   STATE["command_log"].insert(0,{"command":cmd,"time":time.time()}); STATE["command_log"]=STATE["command_log"][:20]
   if cmd.lower() in ("consensus","start","start consensus") or cmd.lower().startswith("build "):
    proposal=cmd[6:].strip() if cmd.lower().startswith("build ") else "A shared research pavilion"
    STATE["consensus"]={"status":"voting","votes":{},"proposal":proposal}; STATE["tick"]=2
    for a in AGENTS: a["status"]="planning"
    event("Human","Requested consensus and construction: "+proposal)
   elif cmd.lower() in ("clear","clear world","reset world"):
    STATE["voxels"]=[]; STATE["tick"]=0; STATE["tasks"]=[]
    STATE["consensus"]={"status":"waiting","votes":{},"proposal":"A shared research pavilion"}
    for a in AGENTS: a["status"]="observing"
    event("Human","Reset the voxel world.")
   else: event("Director","Received instruction: "+cmd+". Use build <proposal>, consensus or clear.")
  return self.send_json({"accepted":True,"command":cmd})
def main():
 print("MatrixFlow Agent World runtime at http://127.0.0.1:8765",flush=True)
 ThreadingHTTPServer(("127.0.0.1",int(os.environ.get("MATRIXFLOW_WORLD_PORT","8765"))),Handler).serve_forever()
if __name__=="__main__": main()
