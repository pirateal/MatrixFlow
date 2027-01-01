#!/usr/bin/env python3
"""Temporary, token-authenticated browser workstation for one Linux runner."""
import json, os, secrets, subprocess, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError
ROOT=Path(os.environ.get("WORKSTATION_ROOT","/home/runner/workspace")).resolve(); ROOT.mkdir(parents=True,exist_ok=True)
TOKEN=os.environ["WORKSTATION_TOKEN"]; MODEL=os.environ.get("OLLAMA_MODEL","qwen2.5:1.5b")
STARTED=time.time(); MAX_SECONDS=min(int(os.environ.get("SESSION_MINUTES","60")),60)*60
HISTORY=[]; LOCK=threading.Lock()
BLOCKED=("sudo ","shutdown","reboot","mkfs","dd if=",":(){",">/dev/","rm -rf /","chmod -R 777 /")
def remaining(): return max(0,int(MAX_SECONDS-(time.time()-STARTED)))
def ollama_chat(messages, tools=None):
    payload={"model":MODEL,"messages":messages,"stream":False}
    if tools: payload["tools"]=tools
    body=json.dumps(payload).encode()
    req=Request("http://127.0.0.1:11434/api/chat",data=body,headers={"Content-Type":"application/json"})
    with urlopen(req,timeout=180) as r: return json.loads(r.read()).get("message",{})
def ollama_ready():
    try:
        with urlopen("http://127.0.0.1:11434/api/tags",timeout=2) as r: return r.status==200
    except Exception: return False
class Handler(BaseHTTPRequestHandler):
    server_version="MatrixFlowWorkstation/0.1"
    def log_message(self,fmt,*args): print("[http] "+fmt%args,flush=True)
    def send_json(self,status,data):
        b=json.dumps(data).encode(); self.send_response(status); self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(b))); self.send_header("Cache-Control","no-store"); self.end_headers(); self.wfile.write(b)
    def authorized(self): return secrets.compare_digest(self.headers.get("Authorization","").removeprefix("Bearer "),TOKEN)
    def do_GET(self):
        if self.path=="/":
            b=Path(__file__).with_name("index.html").read_bytes(); self.send_response(200)
            self.send_header("Content-Type","text/html; charset=utf-8"); self.send_header("Content-Length",str(len(b)))
            self.send_header("Cache-Control","no-store"); self.end_headers(); self.wfile.write(b); return
        if not self.authorized(): self.send_json(401,{"error":"Authentication required"}); return
        if self.path=="/api/status": self.send_json(200,{"model":MODEL,"remaining_seconds":remaining(),"workspace":str(ROOT),"ollama":ollama_ready()}); return
        if self.path=="/api/history":
            with LOCK: self.send_json(200,{"history":HISTORY[-100:]})
            return
        self.send_json(404,{"error":"Not found"})
    def read_body(self):
        n=int(self.headers.get("Content-Length","0"))
        if n>65536: raise ValueError("Request too large")
        return json.loads(self.rfile.read(n) or b"{}")
    def do_POST(self):
        if not self.authorized(): self.send_json(401,{"error":"Authentication required"}); return
        if remaining()<=0: self.send_json(410,{"error":"Session expired"}); return
        try: data=self.read_body()
        except Exception as e: self.send_json(400,{"error":str(e)}); return
        if self.path=="/api/chat":
            prompt=str(data.get("message","")).strip()
            if not prompt or len(prompt)>8000: self.send_json(400,{"error":"Message must contain 1–8000 characters"}); return
            system=("You are the MatrixFlow Linux workstation agent. Be practical and concise. You have one tool, shell.propose, for proposing a Linux shell command. Use it when the user's task requires inspecting or changing the runner. IMPORTANT: proposing a command does not execute it. The user must review and approve every command in the terminal panel. Prefer small, reversible steps; inspect before modifying; explain risks; never propose destructive or privileged operations without explaining why. Ask clarifying questions when goals are unclear. Never claim a command ran unless its terminal result is supplied.")
            tools=[{"type":"function","function":{"name":"shell_propose","description":"Propose one shell command for the user to review and explicitly approve in the terminal. This does not execute the command.","parameters":{"type":"object","properties":{"command":{"type":"string","description":"One Linux shell command, preferably a single safe step."},"reason":{"type":"string","description":"Brief explanation of what the command will do."}},"required":["command","reason"]}}}]
            with LOCK:
                HISTORY.append({"role":"user","content":prompt})
                messages=[{"role":"system","content":system}]+[{"role":m["role"],"content":m["content"]} for m in HISTORY[-24:] if m["role"] in ("user","assistant")]
            try:
                response=ollama_chat(messages,tools)
                answer=response.get("content","") or ""
                calls=response.get("tool_calls",[]) or []
                proposal=None
                if calls:
                    fn=calls[0].get("function",{})
                    args=fn.get("arguments",{})
                    if isinstance(args,str):
                        try: args=json.loads(args)
                        except Exception: args={}
                    proposal={"command":str(args.get("command",""))[:2000],"reason":str(args.get("reason",""))[:1000]}
                    answer=(answer+"\n\n" if answer else "")+"I have prepared a command for you to review. It will not run until you approve it in the terminal."
                with LOCK: HISTORY.append({"role":"assistant","content":answer})
                self.send_json(200,{"reply":answer,"proposal":proposal})
            except Exception as e: self.send_json(502,{"error":"Local model unavailable: "+str(e)})
            return
        if self.path=="/api/command":
            command=str(data.get("command","")).strip(); approved=data.get("approved") is True
            if not command or len(command)>2000: self.send_json(400,{"error":"Command must contain 1–2000 characters"}); return
            if any(x in command.lower() for x in BLOCKED): self.send_json(403,{"error":"Blocked destructive or privileged command"}); return
            if not approved: self.send_json(403,{"error":"Explicit approval required"}); return
            try:
                p=subprocess.run(["bash","-lc",command],cwd=ROOT,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120,env={**os.environ,"PWD":str(ROOT)})
                output=p.stdout[-20000:]
                with LOCK: HISTORY.append({"role":"user","content":"The user approved and ran this terminal command: $ "+command+"\nTerminal exit code: "+str(p.returncode)+"\nOutput:\n"+output+"\nPlease continue the task based on this real result."})
                self.send_json(200,{"exit_code":p.returncode,"output":output,"cwd":str(ROOT)})
            except subprocess.TimeoutExpired: self.send_json(200,{"exit_code":124,"output":"Command timed out after 120 seconds"})
            except Exception as e: self.send_json(500,{"error":str(e)})
            return
        self.send_json(404,{"error":"Not found"})
if __name__=="__main__":
    print("MatrixFlow workstation listening on 0.0.0.0:8765; model="+MODEL+"; workspace="+str(ROOT),flush=True)
    ThreadingHTTPServer(("0.0.0.0",8765),Handler).serve_forever()
