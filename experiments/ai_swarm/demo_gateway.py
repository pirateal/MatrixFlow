#!/usr/bin/env python3
"""Bounded same-origin demo gateway for MatrixFlow's temporary AI preview.

Serves the Swarm Deck and exposes a tiny, allow-listed Ollama chat/agent API.
It never executes shell commands, exposes Ollama's port, or accepts model names
from callers. Intended only for the short-lived GitHub Actions demo runner.
"""
from __future__ import annotations
import argparse, json, os, platform, shutil, sys, time, urllib.error, urllib.request, uuid, threading
from intelligence_fabric import IntelligenceFabric
from collections import defaultdict, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

AGENTS = {
    "coordinator": ("Task Coordinator", "Translate the user's goal into a bounded plan, identify dependencies, and recommend task ownership. Do not claim tasks were dispatched unless the task API confirms it."),
    "architect": ("System Architect", "Design safe, modular MatrixFlow architecture. State assumptions, service boundaries and interfaces."),
    "engineer": ("Implementation Engineer", "Give practical implementation steps, bounded code-level guidance and focused tests."),
    "integrator": ("Integration Engineer", "Connect existing MatrixFlow components through documented APIs; avoid duplicating working subsystems."),
    "researcher": ("Technology Researcher", "Compare relevant technologies and distinguish verified facts from hypotheses."),
    "verifier": ("Independent Verifier", "Challenge claims, inspect test evidence, identify failure modes and demand reproducible results."),
    "performance": ("Performance Engineer", "Analyze CPU cache locality, memory traffic, workload partitioning and measured benchmark results."),
    "operator": ("Operations Engineer", "Inspect service health, agent registrations and task queues. Never perform unapproved destructive operations."),
    "documenter": ("Technical Writer", "Produce accurate architecture notes, API references, test reports and operator runbooks."),
    "tester": ("Verification Engineer", "Create test plans, identify failure modes, and demand measurable evidence."),
}
SYSTEM = ("You are a live MatrixFlow demo assistant. You are connected to a real local Ollama language model. "
          "Be helpful and concise. Never claim you ran code, accessed GitHub, inspected hardware, or changed MatrixFlow "
          "unless the user supplied that evidence. Clearly label proposals versus verified facts.")
LIMIT = 12 * 1024
TOOL_DEFS = [
 {"type":"function","function":{"name":"system_status","description":"Inspect this agent runner's OS, CPU, memory, disk and uptime. Read-only.","parameters":{"type":"object","properties":{},"required":[]}}},
 {"type":"function","function":{"name":"list_models","description":"List models available in this local Ollama runtime. Read-only.","parameters":{"type":"object","properties":{},"required":[]}}},
 {"type":"function","function":{"name":"fabric_status","description":"Inspect this MatrixFlow agent's local worker, service and task registry. Read-only.","parameters":{"type":"object","properties":{},"required":[]}}},
 {"type":"function","function":{"name":"run_self_test","description":"Run bounded health checks for model runtime, task broker and dashboard files. Read-only.","parameters":{"type":"object","properties":{},"required":[]}}},
 {"type":"function","function":{"name":"set_runtime_profile","description":"Change this agent's own bounded inference profile to fast, balanced or detailed.","parameters":{"type":"object","properties":{"profile":{"type":"string","enum":["fast","balanced","detailed"]}},"required":["profile"]}}}
]
PROFILES = {"fast":{"temperature":0.2,"num_predict":112,"num_ctx":2048},
 "balanced":{"temperature":0.25,"num_predict":192,"num_ctx":3072},
 "detailed":{"temperature":0.35,"num_predict":320,"num_ctx":4096}}

def system_status(server):
    mem = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable"): mem[k] = int(v.strip().split()[0]) * 1024
    except Exception: pass
    try:
        disk = shutil.disk_usage("/")
        disk_data = {"total_bytes":disk.total,"free_bytes":disk.free}
    except Exception: disk_data = {}
    try: load = list(os.getloadavg())
    except (AttributeError, OSError): load = []
    return {"hostname":platform.node(),"os":platform.platform(),"architecture":platform.machine(),
      "logical_cpus":os.cpu_count() or 1,"memory":mem,"disk":disk_data,"load_average":load,
      "python":sys.version.split()[0],"uptime_seconds":int(time.time()-server.started),
      "worker_id":server.worker_id,"runtime_profile":server.generation_profile}

def list_models(server):
    req = urllib.request.Request(server.ollama_url + "/api/tags")
    with urllib.request.urlopen(req, timeout=5) as r:
        return {"models":[{"name":m.get("name"),"size":m.get("size")} for m in json.load(r).get("models",[])]}

def run_tool(server, name, arguments):
    if not isinstance(arguments, dict): raise ValueError("tool arguments must be an object")
    if name == "system_status": return system_status(server)
    if name == "list_models": return list_models(server)
    if name == "fabric_status": return server.fabric.snapshot()
    if name == "run_self_test":
        model = list_models(server); fabric = server.fabric.snapshot()
        pages = all((server.static_dir / p).is_file() for p in ("index.html","realtime-avatar.html"))
        return {"model_runtime":"ready" if any(x["name"].split(":")[0] == server.model.split(":")[0] for x in model["models"]) else "missing",
          "fabric_worker_registered":any(w["worker_id"] == server.worker_id and w["online"] for w in fabric["workers"]),
          "dashboard_files_present":pages,"runtime_profile":server.generation_profile}
    if name == "set_runtime_profile":
        profile = arguments.get("profile")
        if profile not in PROFILES: raise ValueError("profile must be fast, balanced or detailed")
        server.generation_profile = profile
        return {"changed":True,"runtime_profile":profile,"settings":PROFILES[profile]}
    raise ValueError("tool is not in the MatrixFlow safe allow-list")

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
                available = {x.get("name") for x in tags}
                ready_a = self.server.model in available
                ready_b = self.server.second_model in available
                ready = ready_a and ready_b
                self.send_json(200 if ready else 503, {"status":"ready" if ready else "model_missing",
                    "provider":"ollama","model":self.server.model,"second_model":self.server.second_model,
                    "models":{"agent_a":ready_a,"agent_b":ready_b},"agents":list(AGENTS),
                    "uptime_seconds":int(time.time()-self.server.started),
                    "worker_id":self.server.worker_id,"fabric":"ready"})
            except Exception as e:
                self.send_json(503, {"status":"model_unavailable","provider":"ollama","model":self.server.model,
                                     "detail":str(e)[:180]})
            return
        if path == "/api/agents":
            self.send_json(200, {"agents":[{"id":k,"name":v[0],"description":v[1]} for k,v in AGENTS.items()]})
            return
        if path == "/api/tools":
            self.send_json(200, {"tools":[{"name":x["function"]["name"],"description":x["function"]["description"]} for x in TOOL_DEFS],
                "policy":"Allow-listed diagnostics and bounded runtime-profile control only. No shell, arbitrary code, secrets or public worker ports."})
            return
        if path == "/api/system/status":
            try: self.send_json(200, system_status(self.server))
            except Exception as e: self.send_json(503, {"error":str(e)[:180]})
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
        if path not in ("/api/chat", "/api/agent/run", "/api/tools/run", "/api/duo/run"):
            self.send_json(404, {"error":"unknown API route"}); return
        if not self.rate_ok():
            self.send_json(429, {"error":"Demo rate limit: 18 requests per minute per client"}); return
        if path == "/api/tools/run":
            try:
                body = self.read_body()
                name = body.get("tool")
                result = run_tool(self.server, name, body.get("arguments", {}))
                self.send_json(200, {"ok":True,"tool":name,"result":result})
            except Exception as e:
                self.send_json(400, {"error":str(e)[:300]})
            return
        if not self.server.inference_lock.acquire(blocking=False):
            self.send_json(503, {"error":"The local model is busy. Please retry in a few seconds."}); return
        try:
            body = self.read_body()
            if path == "/api/duo/run":
                prompt = body.get("message", "")
                if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 3000:
                    raise ValueError("message must contain 1–3000 characters")
                def ask(model, system, user):
                    payload = json.dumps({"model":model,"stream":False,"messages":[
                        {"role":"system","content":system},{"role":"user","content":user}],
                        "options":{"temperature":0.2,"num_predict":120,"num_ctx":2048},
                        "keep_alive":"15m"}).encode()
                    req = urllib.request.Request(self.server.ollama_url + "/api/chat",data=payload,
                        headers={"Content-Type":"application/json"})
                    with urllib.request.urlopen(req,timeout=75) as response:
                        return json.load(response).get("message",{}).get("content","").strip()
                a=ask(self.server.model,"You are Agent A, a concise systems engineer. Answer the user accurately.",prompt.strip())
                if not a: raise RuntimeError("Agent A returned an empty response")
                b=ask(self.server.second_model,"You are Agent B, an independent reviewer. Review Agent A, identify errors or gaps, and add a useful improvement. Be concise.",
                    "User request: "+prompt.strip()+"\\n\\nAgent A said:\\n"+a)
                if not b: raise RuntimeError("Agent B returned an empty response")
                self.send_json(200,{"ok":True,"mode":"two-model-roundtrip","agent_a":{"model":self.server.model,"response":a},
                    "agent_b":{"model":self.server.second_model,"response":b},"worker_id":self.server.worker_id,
                    "transport":"HTTP JSON request/response","done":True}); return
            prompt = body.get("message", "")
            if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 6000:
                raise ValueError("message must contain 1–6000 characters")
            agent = body.get("agent", "architect") if path.endswith("/agent/run") else "architect"
            if agent not in AGENTS: raise ValueError("unknown agent role")
            name, role = AGENTS[agent]
            policy = ("You have safe local tools. Use them when useful to inspect your own host, installed models, "
                "MatrixFlow fabric, run self-tests, or change your own inference profile. Never claim a tool action "
                "succeeded unless its tool result confirms it. No shell, arbitrary code execution, filesystem writes, "
                "secrets, network scanning or unrestricted process control.")
            messages = [{"role":"system","content":SYSTEM + "\nAgent role: " + name + ". " + role + "\n" + policy}]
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
            tools_used=[]; answer=""
            result={}
            for round_index in range(4):
                profile = PROFILES[self.server.generation_profile]
                payload = json.dumps({"model":self.server.model,"messages":messages,"stream":False,
                    "tools":TOOL_DEFS if path.endswith("/agent/run") else [],
                    "options":profile,"keep_alive":"15m"}).encode()
                req = urllib.request.Request(self.server.ollama_url + "/api/chat", data=payload,
                    headers={"Content-Type":"application/json"})
                with urllib.request.urlopen(req, timeout=75) as response: result=json.load(response)
                message = result.get("message", {})
                calls = message.get("tool_calls", []) if path.endswith("/agent/run") else []
                if not calls:
                    answer = message.get("content","").strip(); break
                messages.append(message)
                for call in calls[:4]:
                    fn = call.get("function", {}); tool_name = fn.get("name")
                    arguments = fn.get("arguments", {})
                    if isinstance(arguments, str): arguments = json.loads(arguments or "{}")
                    try:
                        tool_result = run_tool(self.server, tool_name, arguments)
                        tools_used.append({"tool":tool_name,"ok":True})
                    except Exception as tool_error:
                        tool_result = {"error":str(tool_error)[:180]}
                        tools_used.append({"tool":tool_name,"ok":False})
                    messages.append({"role":"tool","content":json.dumps(tool_result,separators=(",",":"))})
            if not answer: raise RuntimeError("Agent did not produce a final answer after its bounded tool cycle")
            self.server.fabric.complete(self.server.worker_id,task_id,lease["lease_token"],
                {"response":answer,"model":self.server.model,"tools_used":tools_used})
            self.server.fabric.send_event(task_id,self.server.worker_id,"browser-session",
                "task.completed",{"characters":len(answer),"model":self.server.model,"tools_used":len(tools_used)})
            self.send_json(200, {"ok":True,"agent":agent,"agent_name":name,"model":self.server.model,
                "response":answer,"task_id":task_id,"worker_id":self.server.worker_id,
                "task_status":"completed","total_duration_ns":result.get("total_duration"),
                "eval_count":result.get("eval_count"),"tools_used":tools_used,
                "runtime_profile":self.server.generation_profile,"done":True})
        except urllib.error.HTTPError as e:
            self.send_json(502, {"error":"model gateway error","detail":e.read(500).decode(errors="replace")})
        except Exception as e:
            status = 504 if isinstance(e, (TimeoutError, urllib.error.URLError)) else (400 if isinstance(e,(ValueError,json.JSONDecodeError)) else 502)
            self.send_json(status, {"error":str(e)[:300]})
        finally:
            self.server.inference_lock.release()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--static-dir",required=True); p.add_argument("--port",type=int,default=8080)
    p.add_argument("--ollama-url",default="http://127.0.0.1:11434")
    p.add_argument("--model",default="qwen2.5:1.5b")
    p.add_argument("--second-model",default="tinyllama:1.1b")
    p.add_argument("--db",default="/tmp/matrixflow-demo.db")
    a=p.parse_args()
    s=ThreadingHTTPServer(("127.0.0.1",a.port),Handler)
    s.static_dir=Path(a.static_dir).resolve(); s.ollama_url=a.ollama_url.rstrip("/")
    s.model=a.model; s.second_model=a.second_model; s.started=time.time(); s.requests=defaultdict(deque)
    s.inference_lock=threading.BoundedSemaphore(1); s.generation_profile="fast"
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
