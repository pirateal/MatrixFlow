#!/usr/bin/env python3
"""Long-polling CPU Ollama worker for the MatrixFlow authenticated relay."""
from __future__ import annotations
import argparse, json, os, threading, time, urllib.parse, urllib.request, urllib.error

SYSTEM_PREFIX = (
    "You are a specialist MatrixFlow engineering agent. Work only on the task below. "
    "Be practical, concise, technically precise, and explicit about uncertainty. "
    "Do not claim to have run commands, inspected files, or changed systems. "
    "You are connected to the controller through an authenticated relay.\n\n"
)

def endpoint(base: str, path: str) -> str:
    return base.rstrip("/") + path

class RelayClient:
    def __init__(self, base: str, token: str, timeout: int = 45):
        parsed=urllib.parse.urlsplit(base)
        if parsed.scheme not in ("https","http") or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError("controller URL must be an HTTP(S) origin")
        if parsed.scheme != "https" and parsed.hostname not in ("127.0.0.1","localhost","::1"):
            raise ValueError("worker relay requires HTTPS except for local testing")
        if parsed.query or parsed.fragment:
            raise ValueError("controller URL cannot contain query or fragment")
        if len(token)<32: raise ValueError("worker token must be at least 32 characters")
        self.base=base.rstrip("/"); self.token=token; self.timeout=timeout

    def request(self, method: str, path: str, body: dict | None = None):
        raw=json.dumps(body).encode() if body is not None else None
        req=urllib.request.Request(endpoint(self.base,path),data=raw,method=method,
          headers={"Authorization":"Bearer "+self.token,"Content-Type":"application/json","Accept":"application/json",
                   "User-Agent":"MatrixFlow-Agent-Worker/1.0"})
        try:
            with urllib.request.urlopen(req,timeout=self.timeout) as response:
                data=response.read(256*1024+1)
                if len(data)>256*1024: raise RuntimeError("controller response exceeds size limit")
                return json.loads(data.decode("utf-8")) if data else {}
        except urllib.error.HTTPError as exc:
            detail=exc.read(1500).decode("utf-8","replace")
            raise RuntimeError("controller HTTP %d: %s"%(exc.code,detail[:1200])) from exc

    def post(self,path,body): return self.request("POST",path,body)

    def stream_model(self, model: str, prompt: str, controller: "RelayClient",
                     worker_id: str, job_id: str, ollama_url: str, timeout: int,
                     history: list[dict] | None = None):
        messages=[{"role":"system","content":SYSTEM_PREFIX}]
        messages.extend(history or [])
        messages.append({"role":"user","content":prompt})
        body={"model":model,"messages":messages,"stream":True,"keep_alive":"15m",
               "options":{"temperature":0.2,"num_ctx":4096,"num_predict":1200}}
        req=urllib.request.Request(endpoint(ollama_url,"/api/chat"),data=json.dumps(body).encode(),
            headers={"Content-Type":"application/json"},method="POST")
        stop=threading.Event()
        def keep_lease():
            while not stop.wait(15):
                try: controller.post("/api/v1/worker/heartbeat",{"worker_id":worker_id,"job_id":job_id})
                except Exception: pass
        keeper=threading.Thread(target=keep_lease,name="worker-lease-heartbeat",daemon=True)
        keeper.start()
        started=time.monotonic(); first=None; buffer=[]; final={}; chars=0
        try:
            with urllib.request.urlopen(req,timeout=timeout) as response:
                for raw in response:
                    if not raw.strip(): continue
                    event=json.loads(raw.decode("utf-8"))
                    part=event.get("message",{}).get("content","")
                    if part:
                        if first is None:
                            first=time.monotonic()
                            print("FIRST_TOKEN_MS",round((first-started)*1000),flush=True)
                        print(part,end="",flush=True)
                        buffer.append(part); chars+=len(part)
                        if sum(map(len,buffer))>=96 or "\n" in part:
                            controller.post("/api/v1/worker/chunk",{
                              "worker_id":worker_id,"job_id":job_id,"content":"".join(buffer)})
                            buffer.clear()
                    if event.get("done"):
                        final=event; break
            if buffer:
                controller.post("/api/v1/worker/chunk",{
                  "worker_id":worker_id,"job_id":job_id,"content":"".join(buffer)})
            if chars==0: raise RuntimeError("Ollama returned an empty response")
            duration=final.get("eval_duration")
            count=final.get("eval_count")
            rate=count/(duration/1_000_000_000) if isinstance(count,(int,float)) and isinstance(duration,(int,float)) and duration>0 else None
            metrics={"model":model,"tokens":count,"eval_duration_ns":duration,
              "tokens_per_second":round(rate,2) if rate else None,
              "time_to_first_token_ms":round((first-started)*1000) if first else None,
              "elapsed_ms":round((time.monotonic()-started)*1000)}
            result=controller.post("/api/v1/worker/complete",{
              "worker_id":worker_id,"job_id":job_id,"metrics":metrics})
            print("\nJOB_COMPLETE",json.dumps({"job_id":job_id,"chars":chars,**metrics}),flush=True)
            return result
        finally:
            stop.set(); keeper.join(timeout=2)

def main():
    p=argparse.ArgumentParser(description="MatrixFlow remote CPU agent worker")
    p.add_argument("--url",default=os.environ.get("MATRIXFLOW_CONTROLLER_URL",""))
    p.add_argument("--worker-id",default=os.environ.get("MATRIXFLOW_WORKER_ID","agent-01"))
    p.add_argument("--role",default=os.environ.get("MATRIXFLOW_WORKER_ROLE","specialist"))
    p.add_argument("--model",default=os.environ.get("SWARM_MODEL","qwen2.5:1.5b"))
    p.add_argument("--ollama-url",default=os.environ.get("OLLAMA_HOST","http://127.0.0.1:11434"))
    p.add_argument("--minutes",type=int,default=25)
    p.add_argument("--timeout",type=int,default=900)
    a=p.parse_args()
    bootstrap_token=os.environ.get("MATRIXFLOW_WORKER_TOKEN","")
    client=RelayClient(a.url,bootstrap_token)
    if not a.worker_id or len(a.worker_id)>80: raise SystemExit("invalid worker id")
    tags=urllib.request.urlopen(endpoint(a.ollama_url,"/api/tags"),timeout=5)
    tags.close()
    registered=client.post("/api/v1/worker/register",{
      "worker_id":a.worker_id,"role":a.role,"model":a.model})
    session_token=registered.get("agent",{}).get("session_token","")
    if len(session_token)<32: raise RuntimeError("controller did not issue a worker session credential")
    client.token=session_token
    print("WORKER_REGISTERED",json.dumps({"worker_id":a.worker_id,"role":a.role,
      "model":a.model,"status":"online","session_auth":"per-worker"}),flush=True)
    deadline=time.monotonic()+max(1,min(a.minutes,35))*60
    completed=0
    while time.monotonic()<deadline:
        try:
            client.post("/api/v1/worker/heartbeat",{"worker_id":a.worker_id})
            result=client.request("GET","/api/v1/worker/claim?worker_id="+urllib.parse.quote(a.worker_id,safe=""))
            job=result.get("job")
            if not job:
                time.sleep(1.25); continue
            print("JOB_CLAIMED",job["job_id"],flush=True)
            try:
                client.stream_model(a.model,job["prompt"],client,a.worker_id,job["job_id"],
                  a.ollama_url,a.timeout,job.get("history",[]))
                completed+=1
            except Exception as exc:
                try: client.post("/api/v1/worker/complete",{
                  "worker_id":a.worker_id,"job_id":job["job_id"],
                  "error":type(exc).__name__+": "+str(exc)[:800]})
                except Exception: pass
                print("JOB_FAILED",job["job_id"],str(exc),flush=True)
        except (urllib.error.URLError,TimeoutError,ConnectionError) as exc:
            print("RELAY_RETRY",str(exc)[:300],flush=True); time.sleep(3)
        except Exception as exc:
            print("WORKER_ERROR",type(exc).__name__,str(exc)[:300],flush=True); time.sleep(3)
    print("WORKER_SESSION_END",json.dumps({"worker_id":a.worker_id,"completed_jobs":completed}),flush=True)

if __name__=="__main__": main()
