#!/usr/bin/env python3
"""Small authenticated job bridge for the two-runner Claude Code experiment."""
import argparse, json, os, queue, secrets, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
from pathlib import Path

TOKEN = os.environ["MF_BRIDGE_TOKEN"]
JOBS = {}
PENDING = queue.Queue()
LOCK = threading.Lock()
class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_): pass
    def send_json(self, code, obj):
        data=json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(data))); self.end_headers(); self.wfile.write(data)
    def authorized(self):
        return secrets.compare_digest(self.headers.get("Authorization",""), "Bearer "+TOKEN)
    def do_GET(self):
        if not self.authorized(): return self.send_json(401,{"error":"unauthorized"})
        path=urlparse(self.path).path
        if path=="/health": return self.send_json(200,{"ok":True,"time":time.time()})
        if path=="/worker/poll":
            try: job=PENDING.get(timeout=20)
            except queue.Empty: return self.send_json(200,{"task":None})
            return self.send_json(200,{"task":job})
        if path.startswith("/result/"):
            jid=path.rsplit("/",1)[-1]
            with LOCK: job=JOBS.get(jid)
            return self.send_json(200,job or {"error":"unknown job"})
        if path=="/status":
            with LOCK: return self.send_json(200,{"jobs":list(JOBS.values())})
        return self.send_json(404,{"error":"not found"})
    def do_POST(self):
        if not self.authorized(): return self.send_json(401,{"error":"unauthorized"})
        path=urlparse(self.path).path
        try: data=json.loads(self.rfile.read(int(self.headers.get("Content-Length","0"))) or b"{}")
        except Exception: return self.send_json(400,{"error":"invalid json"})
        if path=="/submit":
            command=data.get("command","")
            if not isinstance(command,str) or not command.strip() or len(command)>12000:
                return self.send_json(400,{"error":"command must be 1..12000 chars"})
            jid=uuid.uuid4().hex
            job={"id":jid,"command":command,"state":"queued","created":time.time()}
            with LOCK: JOBS[jid]=job
            PENDING.put(job)
            return self.send_json(200,{"id":jid,"state":"queued"})
        if path.startswith("/worker/result/"):
            jid=path.rsplit("/",1)[-1]
            with LOCK:
                job=JOBS.get(jid)
                if not job: return self.send_json(404,{"error":"unknown job"})
                job.update({"state":"complete","exit_code":int(data.get("exit_code",1)),
                            "stdout":str(data.get("stdout",""))[-30000:],
                            "stderr":str(data.get("stderr",""))[-12000:],"finished":time.time()})
            return self.send_json(200,{"ok":True})
        return self.send_json(404,{"error":"not found"})
    def do_PUT(self):
        if not self.authorized(): return self.send_json(401,{"error":"unauthorized"})
        return self.send_json(404,{"error":"not found"})
if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--host",default="127.0.0.1"); p.add_argument("--port",type=int,default=8765)
    a=p.parse_args(); print(f"bridge listening on {a.host}:{a.port}",flush=True)
    ThreadingHTTPServer((a.host,a.port),Handler).serve_forever()
