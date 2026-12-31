#!/usr/bin/env python3
"""Bounded same-origin demo gateway for MatrixFlow's temporary AI preview.

Serves the Swarm Deck and exposes a tiny, allow-listed Ollama chat/agent API.
It never executes shell commands, exposes Ollama's port, or accepts model names
from callers. Intended only for the short-lived GitHub Actions demo runner.
"""
from __future__ import annotations
import argparse, json, os, platform, time, urllib.error, urllib.request, uuid
from intelligence_fabric import IntelligenceFabric
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

AGENTS = {
    "architect": ("System Architect", "Design safe, modular MatrixFlow architecture. State assumptions and interfaces."),
    "engineer": ("Implementation Engineer", "Give practical implementation steps, tests, and bounded code-level guidance."),
    "researcher": ("Technology Researcher", "Compare relevant technologies and distinguish verified facts from hypotheses."),
    "tester": ("Verification Engineer", "Create test plans, identify failure modes, and demand measurable evidence."),
}
SYSTEM = ("You are a live MatrixFlow demo assistant. You are connected to a real local Ollama language model. "
          "Be helpful and concise. Never claim you ran code, accessed GitHub, inspected hardware, or changed MatrixFlow "
          "unless the user supplied that evidence. Clearly label proposals versus verified facts.")
LIMIT = 12 * 1024

class Handler(BaseHTTPRequestHandler):
    server_version = "MatrixFlowDemo/1.0"
    def log_message(self, fmt, *args):
        print("%s - %s" % (self.client_address[0], fmt % args), flush=True)
    def send_json(self, status, obj):
        data = json.dumps(obj, separators=(",", ":")).encode()
        self.send_response(status); self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data))); self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff"); self.end_headers(); self.wfile.write(data)
    def read_body(self):
        n = int(self.headers.get("Content-Length", "0"))
        if n < 1 or n > LIMIT: raise ValueError("Request must be between 1 byte and 12 KiB")
        raw = self.rfile.read(n)
        value = json.loads(raw)
        if not isinstance(value, dict): raise ValueError("JSON object required")
        return value
    def rate_ok(self):
        now = time.time(); key = self.client_address[0]
        q = self.server.requests[key]
        while q and q[0] < now - 60: q.popleft()
        if len(q) >= 18: return False
        q.append(now); return True
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/api/health":
            try:
                req = urllib.request.Request(self.server.ollama_url + "/api/tags")
                with urllib.request.urlopen(req, timeout=4) as r: tags = json.load(r).get("models", [])
                ready = any(x.get("name", "").split(":")[0] == self.server.model.split(":")[0] for x in tags)
                self.send_json(200 if ready else 503, {"status":"ready" if ready else "model_missing",
                    "provider":"ollama","model":self.server.model,"agents":list(AGENTS),
                    "uptime_seconds":int(time.time()-self.server.started),
                    "worker_id":self.server.worker_id,"fabric":"ready"})
            except Exception as e:
                self.send_json(503, {"status":"model_unavailable","provider":"ollama","model":self.server.model,
                                     "detail":str(e)[:180]})
            return
        if path == "/api/agents":
            self.send_json(200, {"agents":[{"id":k,"name":v[0],"description":v[1]} for k,v in AGENTS.items()]})
            return
        if path == "/api/fabric/status":
            self.send_json(200, self.server.fabric.snapshot())
            return
        if path.startswith("/api/"):
            self.send_json(404, {"error":"unknown API route"}); return
        if path == "/": path = "/index.html"
        target = (self.server.static_dir / path.lstrip("/")).resolve()
        if self.server.static_dir not in target.parents and target != self.server.static_dir:
            self.send_json(403, {"error":"forbidden"}); return
        if not target.is_file():
            self.send_json(404, {"error":"not found"}); return
        data = target.read_bytes()
        mime = "text/html; charset=utf-8" if target.suffix == ".html" else "application/octet-stream"
        if target.suffix == ".css": mime = "text/css; charset=utf-8"
        if target.suffix == ".js": mime = "text/javascript; charset=utf-8"
        self.send_response(200); self.send_header("Content-Type", mime); self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options","nosniff"); self.end_headers(); self.wfile.write(data)
    def do_POST(self):
        path = urlparse(self.path).path
        if path not in ("/api/chat", "/api/agent/run"):
            self.send_json(404, {"error":"unknown API route"}); return
        if not self.rate_ok():
            self.send_json(429, {"error":"Demo rate limit: 18 requests per minute per client"}); return
        try:
            body = self.read_body()
            prompt = body.get("message", "")
            if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 6000:
                raise ValueError("message must contain 1–6000 characters")
            agent = body.get("agent", "architect") if path.endswith("/agent/run") else "architect"
            if agent not in AGENTS: raise ValueError("unknown agent role")
            name, role = AGENTS[agent]
            messages = [{"role":"system","content":SYSTEM + "\nAgent role: " + name + ". " + role}]
            history = body.get("history", [])
            if not isinstance(history, list) or len(history) > 8: raise ValueError("history must contain at most 8 messages")
            for item in history:
                if not isinstance(item, dict) or item.get("role") not in ("user","assistant") or not isinstance(item.get("content"),str):
                    raise ValueError("invalid history message")
                messages.append({"role":item["role"],"content":item["content"][:3000]})
            messages.append({"role":"user","content":prompt.strip()})
            task_id=uuid.uuid4().hex
            capability="agent.run" if path.endswith("/agent/run") else "llm.chat"
            self.server.fabric.submit(task_id,"agent.chat",{"message":prompt.strip(),"agent":agent},
                capability,0.25,256,"user",priority=10)
            self.server.fabric.send_event(task_id,"browser-session",self.server.worker_id,
                "task.accepted",{"agent":agent})
            lease=self.server.fabric.claim(self.server.worker_id,lease_seconds=180)
            if lease is None:
                self.send_json(503,{"error":"No MatrixFlow worker capacity available"}); return
            payload = json.dumps({"model":self.server.model,"messages":messages,"stream":False,
                                  "options":{"temperature":0.25,"num_predict":320}}).encode()
            req = urllib.request.Request(self.server.ollama_url + "/api/chat", data=payload,
                headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(req, timeout=180) as response: result=json.load(response)
            answer = result.get("message",{}).get("content","").strip()
            if not answer: raise RuntimeError("Ollama returned an empty response")
            self.server.fabric.complete(self.server.worker_id,task_id,lease["lease_token"],
                {"response":answer,"model":self.server.model})
            self.server.fabric.send_event(task_id,self.server.worker_id,"browser-session",
                "task.completed",{"characters":len(answer),"model":self.server.model})
            self.send_json(200, {"ok":True,"agent":agent,"agent_name":name,"model":self.server.model,
                "response":answer,"task_id":task_id,"worker_id":self.server.worker_id,
                "task_status":"completed","total_duration_ns":result.get("total_duration"),
                "eval_count":result.get("eval_count"),"done":True})
        except urllib.error.HTTPError as e:
            self.send_json(502, {"error":"model gateway error","detail":e.read(500).decode(errors="replace")})
        except Exception as e:
            self.send_json(400 if isinstance(e,(ValueError,json.JSONDecodeError)) else 502,
                           {"error":str(e)[:300]})

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--static-dir",required=True); p.add_argument("--port",type=int,default=8080)
    p.add_argument("--ollama-url",default="http://127.0.0.1:11434")
    p.add_argument("--model",default="qwen2.5:1.5b")
    p.add_argument("--db",default="/tmp/matrixflow-demo.db")
    a=p.parse_args()
    s=ThreadingHTTPServer(("127.0.0.1",a.port),Handler)
    s.static_dir=Path(a.static_dir).resolve(); s.ollama_url=a.ollama_url.rstrip("/")
    s.model=a.model; s.started=time.time(); s.requests=defaultdict(deque)
    s.fabric=IntelligenceFabric(a.db)
    s.worker_id="demo-preview-worker"
    architecture=platform.machine().lower()
    if architecture not in ("x86_64","aarch64","arm64"): architecture="x86_64"
    s.fabric.register_worker(s.worker_id,
        {"architecture":architecture,"logical_cpus":max(1,os.cpu_count() or 2),"memory_mb":8192},
        [{"service_id":"demo-qwen-agent","service_type":"llm",
          "capabilities":["llm.chat","agent.run"],"cpu_cores":0.5,"memory_mb":1024,"status":"ready"}])
    print(json.dumps({"event":"gateway_started","port":a.port,"model":a.model,"worker_id":s.worker_id,"fabric":"ready"}),flush=True)
    s.serve_forever()

if __name__=="__main__": main()
