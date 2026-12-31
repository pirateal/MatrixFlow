#!/usr/bin/env python3
"""Ephemeral authenticated coordinator with shared files and agent messaging."""
import json, os, pathlib, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
ROOT=pathlib.Path(os.environ.get("MATRIXFLOW_SHARED_DIR","shared-workspace")).resolve()
ROOT.mkdir(parents=True,exist_ok=True)
TOKEN=os.environ["MATRIXFLOW_SWARM_TOKEN"]
LOCK=threading.Lock(); MESSAGES=[]; COMPLETED=set(); FAILED={}
class Handler(BaseHTTPRequestHandler):
 def reply(self,status,obj):
  data=json.dumps(obj).encode(); self.send_response(status); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)
 def authorized(self): return self.headers.get("Authorization")=="Bearer "+TOKEN
 def do_GET(self):
  if not self.authorized(): return self.reply(401,{"error":"unauthorized"})
  if self.path=="/health": return self.reply(200,{"ok":True})
  if self.path=="/status":
   with LOCK: return self.reply(200,{"completed":len(COMPLETED),"agents":sorted(COMPLETED),"failed":FAILED,"accounted":len(COMPLETED)+len(FAILED)})
  if self.path=="/messages":
   with LOCK: return self.reply(200,{"messages":MESSAGES[-200:]})
  if self.path.startswith("/files/"):
   name=self.path[len("/files/"):]
   if not name or ".." in pathlib.PurePosixPath(name).parts or name.startswith("/"): return self.reply(400,{"error":"bad path"})
   p=(ROOT/name).resolve()
   if ROOT not in p.parents: return self.reply(400,{"error":"bad path"})
   if not p.is_file(): return self.reply(404,{"error":"not found"})
   return self.reply(200,{"path":name,"content":p.read_text(errors="replace")})
  return self.reply(404,{"error":"not found"})
 def do_POST(self):
  if not self.authorized(): return self.reply(401,{"error":"unauthorized"})
  try: body=json.loads(self.rfile.read(int(self.headers.get("Content-Length","0"))) or b"{}")
  except Exception: return self.reply(400,{"error":"invalid json"})
  if self.path=="/messages":
   row={"agent":str(body.get("agent","unknown"))[:40],"text":str(body.get("text",""))[:12000],"time":time.time()}
   with LOCK: MESSAGES.append(row)
   return self.reply(200,{"accepted":True,"message":row})
  if self.path=="/files":
   name=str(body.get("path",""))
   if not name or ".." in pathlib.PurePosixPath(name).parts or name.startswith("/"): return self.reply(400,{"error":"bad path"})
   p=(ROOT/name).resolve()
   if ROOT not in p.parents: return self.reply(400,{"error":"bad path"})
   p.parent.mkdir(parents=True,exist_ok=True); p.write_text(str(body.get("content","")))
   return self.reply(200,{"saved":True,"path":name,"bytes":p.stat().st_size})
  if self.path=="/complete":
   agent=str(body.get("agent",""))[:40]
   if not agent: return self.reply(400,{"error":"agent required"})
   with LOCK: COMPLETED.add(agent); FAILED.pop(agent,None)
   return self.reply(200,{"completed":len(COMPLETED),"agent":agent})
  if self.path=="/fail":
   agent=str(body.get("agent",""))[:40]; reason=str(body.get("reason","unspecified"))[:1000]
   if not agent: return self.reply(400,{"error":"agent required"})
   with LOCK: FAILED[agent]=reason
   return self.reply(200,{"failed":len(FAILED),"agent":agent})
  return self.reply(404,{"error":"not found"})
 def log_message(self,*_): pass
ThreadingHTTPServer(("0.0.0.0",8765),Handler).serve_forever()
