"""MatrixFlow unified distributed AI controller."""
from __future__ import annotations
import argparse,json,os,time
from concurrent.futures import ThreadPoolExecutor,as_completed
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from .protocol import Authenticator,canonical,request_json
from .scheduler import choose_worker,plan_model
from .adapters import ollama_chat,openai_chat
class ControllerServer(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self,address,key):
        self.key=key; self.auth=Authenticator(key); self.workers={}; self.lock=__import__("threading").RLock()
        super().__init__(address,ControllerHandler)
    def snapshot(self):
        with self.lock: return [dict(v) for v in self.workers.values() if time.time()-v.get("last_seen",0)<60]
    def register(self,info):
        required=("worker_id","architecture","free_memory_bytes","total_memory_bytes","max_concurrency","endpoint")
        if any(k not in info for k in required): raise ValueError("worker registration missing required fields")
        if not isinstance(info["worker_id"],str) or len(info["worker_id"])>128: raise ValueError("invalid worker_id")
        if not str(info["endpoint"]).startswith(("http://","https://")): raise ValueError("invalid endpoint")
        record=dict(info); record["last_seen"]=time.time(); record["state"]="ready"
        with self.lock: self.workers[record["worker_id"]]=record
        return {"registered":True,"worker_id":record["worker_id"]}
class ControllerHandler(BaseHTTPRequestHandler):
    server:ControllerServer
    def log_message(self,*args): pass
    def send_json(self,status,value):
        body=canonical(value); self.send_response(status); self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
    def read_payload(self):
        n=int(self.headers.get("Content-Length","0"))
        if n<0 or n>8*1024*1024: raise ValueError("request too large")
        body=self.rfile.read(n)
        if not self.server.auth.verify(self.headers,body): raise PermissionError("authentication failed")
        return json.loads(body or b"{}")
    def do_GET(self):
        if self.path=="/health": self.send_json(200,{"ok":True,"workers":len(self.server.snapshot())})
        elif self.path=="/v1/workers": self.send_json(200,{"workers":self.server.snapshot()})
        else: self.send_json(404,{"error":"not found"})
    def do_POST(self):
        try: data=self.read_payload()
        except PermissionError as exc: self.send_json(401,{"error":str(exc)}); return
        except Exception as exc: self.send_json(400,{"error":str(exc)}); return
        try:
            if self.path=="/v1/register": self.send_json(200,self.server.register(data)); return
            if self.path=="/v1/dispatch":
                worker=choose_worker(self.server.snapshot(),required_memory=int(data.get("required_memory",0)),model_id=data.get("model_id"))
                result=request_json(worker["endpoint"].rstrip("/")+"/v1/execute",data["task"],key=self.server.key,timeout=int(data.get("timeout",60)))
                self.send_json(200,{"strategy":"scheduled-single","worker_id":worker["worker_id"],"result":result}); return
            if self.path=="/v1/infer":
                model=data.get("model"); messages=data.get("messages")
                if not isinstance(model,str) or len(model)>256 or not isinstance(messages,list) or not messages or len(messages)>128: raise ValueError("model and 1..128 messages are required")
                replicas=[w for w in self.server.snapshot() if model in w.get("loaded_models",[]) and w.get("inference_endpoint") and w.get("inference_backend") in ("ollama","openai")]
                worker=choose_worker(replicas,model_id=model)
                if worker["inference_backend"]=="ollama":
                    response=ollama_chat(worker["inference_endpoint"],model,messages,timeout=int(data.get("timeout",180)),options=data.get("options"))
                else:
                    response=openai_chat(worker["inference_endpoint"],model,messages,timeout=int(data.get("timeout",180)))
                self.send_json(200,{"strategy":"replica-routing","worker_id":worker["worker_id"],"backend":worker["inference_backend"],"response":response}); return
            if self.path=="/v1/pipeline":
                stages=data.get("stages",[])
                if not stages or len(stages)>32: raise ValueError("pipeline requires 1..32 stages")
                workers=self.server.snapshot(); value=data.get("values",[]); trace=[]
                for stage in stages:
                    worker=choose_worker(workers,required_memory=int(stage.get("required_memory",0)))
                    payload={"op":"pipeline_stage","input":{"stage":stage["op"],"values":value,"factor":stage.get("factor",1),"bias":stage.get("bias",0)}}
                    response=request_json(worker["endpoint"].rstrip("/")+"/v1/execute",payload,key=self.server.key)
                    value=response["result"]["values"]; trace.append({"stage":stage["op"],"worker_id":worker["worker_id"],"elapsed_ms":response["elapsed_ms"]})
                self.send_json(200,{"strategy":"pipeline","values":value,"trace":trace}); return
            if self.path=="/v1/moe":
                experts=data.get("experts",[]); values=data.get("values",[])
                if not experts or len(experts)>128: raise ValueError("experts must contain 1..128 entries")
                workers=self.server.snapshot(); futures={}
                with ThreadPoolExecutor(max_workers=min(len(experts),32)) as pool:
                    for expert in experts:
                        worker=choose_worker(workers,required_memory=int(expert.get("required_memory",0)),model_id=expert.get("model_id"))
                        # Spread simultaneous expert work by reserving a temporary scheduling slot.
                        worker["active_tasks"]=int(worker.get("active_tasks",0))+1
                        payload={"op":"expert","input":{"values":values,"scale":expert.get("scale",1),"bias":expert.get("bias",0),"expert_id":expert["expert_id"]}}
                        futures[pool.submit(request_json,worker["endpoint"].rstrip("/")+"/v1/execute",payload,self.server.key)]=(expert,worker)
                    results=[]
                    for future in as_completed(futures):
                        expert,worker=futures[future]; response=future.result()
                        results.append({"expert_id":expert["expert_id"],"worker_id":worker["worker_id"],"values":response["result"]["values"],"elapsed_ms":response["elapsed_ms"]})
                results.sort(key=lambda x:x["expert_id"])
                self.send_json(200,{"strategy":"expert-parallel-reference","results":results}); return
            if self.path=="/v1/models/plan": self.send_json(200,plan_model(data["manifest"],self.server.snapshot())); return
            if self.path=="/v1/replicas":
                model_id=data.get("model_id"); matches=[w for w in self.server.snapshot() if model_id in w.get("loaded_models",[])]
                self.send_json(200,{"model_id":model_id,"replicas":matches}); return
            raise ValueError("unknown endpoint")
        except Exception as exc: self.send_json(409,{"error":str(exc)})
def main():
    p=argparse.ArgumentParser(); p.add_argument("--host",default="0.0.0.0"); p.add_argument("--port",type=int,default=8765)
    p.add_argument("--key",default=os.environ.get("MF_SHARED_KEY")); a=p.parse_args()
    if not a.key: p.error("set MF_SHARED_KEY (minimum 24 characters)")
    s=ControllerServer((a.host,a.port),a.key); print(f"MatrixFlow controller listening on {a.host}:{a.port}",flush=True); s.serve_forever()
if __name__=="__main__": main()
