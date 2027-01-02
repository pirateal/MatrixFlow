"""MatrixFlow unified distributed AI controller."""
from __future__ import annotations
import argparse,json,os,time,threading,sqlite3
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from .protocol import Authenticator,canonical,request_json,configure_server_tls
from .scheduler import choose_worker,plan_model
from .adapters import ollama_chat,openai_chat
class ControllerServer(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self,address,key,state_db="matrixflow-controller.sqlite3"):
        self.key=key; self.auth=Authenticator(key); self.workers={}; self.reservations={}; self.lock=threading.RLock()
        self.state_db=Path(state_db); self.state_db.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.state_db,timeout=30,check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL"); self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS workers(worker_id TEXT PRIMARY KEY,info_json TEXT NOT NULL,last_seen REAL NOT NULL)")
        for worker_id,info_json,last_seen in self.db.execute("SELECT worker_id,info_json,last_seen FROM workers"):
            info=json.loads(info_json); info["last_seen"]=float(last_seen); self.workers[worker_id]=info
        self.db.commit()
        super().__init__(address,ControllerHandler)
    def server_close(self):
        try: super().server_close()
        finally: self.db.close()
    def snapshot(self):
        with self.lock:
            now=time.time(); result=[]
            for value in self.workers.values():
                if now-value.get("last_seen",0)>=60: continue
                record=dict(value); record["active_tasks"]=int(record.get("active_tasks",0))+self.reservations.get(record["worker_id"],0)
                result.append(record)
            return result
    def reserve(self,worker_id):
        with self.lock: self.reservations[worker_id]=self.reservations.get(worker_id,0)+1
    def release(self,worker_id):
        with self.lock:
            count=self.reservations.get(worker_id,0)-1
            if count>0: self.reservations[worker_id]=count
            else: self.reservations.pop(worker_id,None)
    def register(self,info):
        required=("worker_id","architecture","free_memory_bytes","total_memory_bytes","max_concurrency","endpoint")
        if any(k not in info for k in required): raise ValueError("worker registration missing required fields")
        if not isinstance(info["worker_id"],str) or len(info["worker_id"])>128: raise ValueError("invalid worker_id")
        if not str(info["endpoint"]).startswith(("http://","https://")): raise ValueError("invalid endpoint")
        record=dict(info); record["last_seen"]=time.time(); record["state"]="ready"
        with self.lock:
            self.workers[record["worker_id"]]=record
            self.db.execute("INSERT INTO workers(worker_id,info_json,last_seen) VALUES(?,?,?) ON CONFLICT(worker_id) DO UPDATE SET info_json=excluded.info_json,last_seen=excluded.last_seen",
                            (record["worker_id"],json.dumps(record,sort_keys=True),record["last_seen"]))
            self.db.commit()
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
                worker=choose_worker(self.server.snapshot(),required_memory=int(data.get("required_memory",0)),model_id=data.get("model_id"),required_cache_bytes=int(data.get("required_cache_bytes",0)))
                self.server.reserve(worker["worker_id"])
                try: result=request_json(worker["endpoint"].rstrip("/")+"/v1/execute",data["task"],key=self.server.key,timeout=int(data.get("timeout",60)))
                finally: self.server.release(worker["worker_id"])
                self.send_json(200,{"strategy":"scheduled-single","worker_id":worker["worker_id"],"result":result}); return
            if self.path=="/v1/infer":
                model=data.get("model"); messages=data.get("messages")
                if not isinstance(model,str) or len(model)>256 or not isinstance(messages,list) or not messages or len(messages)>128: raise ValueError("model and 1..128 messages are required")
                replicas=[w for w in self.server.snapshot() if model in w.get("loaded_models",[]) and w.get("inference_endpoint") and w.get("inference_backend") in ("ollama","openai")]
                worker=choose_worker(replicas,model_id=model); self.server.reserve(worker["worker_id"])
                try:
                    if worker["inference_backend"]=="ollama":
                        response=ollama_chat(worker["inference_endpoint"],model,messages,timeout=int(data.get("timeout",180)),options=data.get("options"))
                    else: response=openai_chat(worker["inference_endpoint"],model,messages,timeout=int(data.get("timeout",180)))
                finally: self.server.release(worker["worker_id"])
                self.send_json(200,{"strategy":"replica-routing","worker_id":worker["worker_id"],"backend":worker["inference_backend"],"response":response}); return
            if self.path=="/v1/pipeline":
                stages=data.get("stages",[])
                if not stages or len(stages)>32: raise ValueError("pipeline requires 1..32 stages")
                workers=self.server.snapshot(); value=data.get("values",[]); trace=[]
                for stage in stages:
                    worker=choose_worker(workers,required_memory=int(stage.get("required_memory",0)),required_cache_bytes=int(stage.get("required_cache_bytes",0)))
                    self.server.reserve(worker["worker_id"])
                    try:
                        payload={"op":"pipeline_stage","input":{"stage":stage["op"],"values":value,"factor":stage.get("factor",1),"bias":stage.get("bias",0)}}
                        response=request_json(worker["endpoint"].rstrip("/")+"/v1/execute",payload,key=self.server.key)
                    finally: self.server.release(worker["worker_id"])
                    value=response["result"]["values"]; trace.append({"stage":stage["op"],"worker_id":worker["worker_id"],"elapsed_ms":response["elapsed_ms"]})
                    for item in workers:
                        if item["worker_id"]==worker["worker_id"]: item["active_tasks"]=int(item.get("active_tasks",0))+1
                self.send_json(200,{"strategy":"pipeline","values":value,"trace":trace}); return
            if self.path=="/v1/moe":
                experts=data.get("experts",[]); values=data.get("values",[])
                if not experts or len(experts)>128: raise ValueError("experts must contain 1..128 entries")
                top_k=int(data.get("top_k",len(experts)))
                if not 1<=top_k<=len(experts): raise ValueError("top_k must be between 1 and expert count")
                scores=data.get("expert_scores",{})
                experts=sorted(experts,key=lambda e:(-float(scores.get(str(e["expert_id"]),e.get("score",0))),str(e["expert_id"])))[:top_k]
                futures={}
                with ThreadPoolExecutor(max_workers=min(len(experts),32)) as pool:
                    for expert in experts:
                        worker=choose_worker(self.server.snapshot(),required_memory=int(expert.get("required_memory",0)),model_id=expert.get("model_id"))
                        self.server.reserve(worker["worker_id"])
                        payload={"op":"expert","input":{"values":values,"scale":expert.get("scale",1),"bias":expert.get("bias",0),"expert_id":expert["expert_id"]}}
                        futures[pool.submit(request_json,worker["endpoint"].rstrip("/")+"/v1/execute",payload,self.server.key)]=(expert,worker)
                    results=[]
                    for future in as_completed(futures):
                        expert,worker=futures[future]
                        try: response=future.result()
                        finally: self.server.release(worker["worker_id"])
                        results.append({"expert_id":expert["expert_id"],"worker_id":worker["worker_id"],"values":response["result"]["values"],"elapsed_ms":response["elapsed_ms"]})
                results.sort(key=lambda x:x["expert_id"])
                self.send_json(200,{"strategy":"expert-parallel-reference","top_k":top_k,"selected_experts":[x["expert_id"] for x in results],"results":results}); return
            if self.path=="/v1/models/plan": self.send_json(200,plan_model(data["manifest"],self.server.snapshot())); return
            if self.path=="/v1/replicas":
                model_id=data.get("model_id"); matches=[w for w in self.server.snapshot() if model_id in w.get("loaded_models",[])]
                self.send_json(200,{"model_id":model_id,"replicas":matches}); return
            raise ValueError("unknown endpoint")
        except Exception as exc: self.send_json(409,{"error":str(exc)})
def main():
    p=argparse.ArgumentParser(); p.add_argument("--host",default="0.0.0.0"); p.add_argument("--port",type=int,default=8765)
    p.add_argument("--key",default=os.environ.get("MF_SHARED_KEY")); p.add_argument("--state-db",default="matrixflow-controller.sqlite3"); p.add_argument("--tls-cert"); p.add_argument("--tls-key"); p.add_argument("--client-ca"); a=p.parse_args()
    if not a.key: p.error("set MF_SHARED_KEY (minimum 24 characters)")
    s=ControllerServer((a.host,a.port),a.key,a.state_db)
    if a.tls_cert or a.tls_key: configure_server_tls(s,a.tls_cert,a.tls_key,a.client_ca)
    print(f"MatrixFlow controller listening on {a.host}:{a.port}",flush=True); s.serve_forever()
if __name__=="__main__": main()
