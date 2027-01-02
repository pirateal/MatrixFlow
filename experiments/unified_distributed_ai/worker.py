"""CPU-only MatrixFlow worker service with authenticated content-addressed shard storage."""
from __future__ import annotations
import argparse,base64,hashlib,json,os,platform,re,socket,threading,time,tempfile
from pathlib import Path
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from .protocol import Authenticator,canonical,request_json,configure_server_tls
from .fp4_kernels import matmul as fp4_matmul
_SHA=re.compile(r"^[0-9a-f]{64}$")
def memory():
    total=available=0
    try:
        for line in open("/proc/meminfo",encoding="utf-8"):
            k,v=line.split(":",1)
            if k=="MemTotal": total=int(v.split()[0])*1024
            elif k=="MemAvailable": available=int(v.split()[0])*1024
    except OSError: pass
    return total,available
def cpu_count():
    try: return len(os.sched_getaffinity(0))
    except (AttributeError,OSError): return os.cpu_count() or 1
def cpu_load_percent():
    try: return round(min(100.0,os.getloadavg()[0]/max(1,cpu_count())*100),2)
    except (AttributeError,OSError): return 0.0
def cache_topology():
    root=Path("/sys/devices/system/cpu/cpu0/cache"); entries=[]
    for item in sorted(root.glob("index*")):
        try:
            level=int((item/"level").read_text().strip())
            kind=(item/"type").read_text().strip()
            raw=(item/"size").read_text().strip().upper()
            multiplier=1024**2 if raw.endswith("M") else 1024 if raw.endswith("K") else 1
            size=int(raw.rstrip("KM"))*multiplier
            entries.append({"level":level,"type":kind,"size_bytes":size})
        except (OSError,ValueError): continue
    return entries
def execute(task):
    op=task.get("op"); data=task.get("input",{})
    if op=="echo": return {"echo":data}
    if op=="fp4_add":
        a,b=data.get("a",[]),data.get("b",[])
        if len(a)!=len(b) or len(a)>100000: raise ValueError("invalid FP4 vector lengths")
        return {"values":[(int(x)+int(y))&15 for x,y in zip(a,b)]}
    if op=="fp4_matmul": return {"c":fp4_matmul(data["a"],data["b"],tile=int(data.get("tile",16)))}
    if op=="matmul_i32":
        a,b=data["a"],data["b"]
        if not a or not b or len(a[0])!=len(b) or len(a)>256 or len(b[0])>256: raise ValueError("invalid matrix")
        return {"c":[[sum(int(a[i][k])*int(b[k][j]) for k in range(len(b))) for j in range(len(b[0]))] for i in range(len(a))]}
    if op=="expert":
        x=[float(v) for v in data.get("values",[])]
        if len(x)>65536: raise ValueError("expert input too large")
        return {"values":[max(0.0,v*float(data.get("scale",1))+float(data.get("bias",0))) for v in x],"expert_id":data.get("expert_id")}
    if op=="pipeline_stage":
        x=[float(v) for v in data.get("values",[])]; stage=data.get("stage")
        if stage=="scale": x=[v*float(data.get("factor",1)) for v in x]
        elif stage=="relu": x=[max(0.0,v) for v in x]
        elif stage=="bias": x=[v+float(data.get("bias",0)) for v in x]
        else: raise ValueError("unsupported pipeline stage")
        return {"values":x,"stage":stage}
    if op=="health_probe": return {"ok":True,"cpu_count":cpu_count()}
    raise ValueError(f"unsupported operation: {op}")
class WorkerServer(ThreadingHTTPServer):
    daemon_threads=True
    def __init__(self,address,key,worker_id,controller=None,max_concurrency=4,locality_group="default",advertise_endpoint=None,inference_backend=None,inference_endpoint=None,models=None,storage_dir=".matrixflow-worker-data"):
        self.worker_id=worker_id; self.key=key; self.auth=Authenticator(key); self.controller=controller
        self.max_concurrency=max(1,int(max_concurrency)); self.locality_group=locality_group
        self.advertise_endpoint=advertise_endpoint; self.inference_backend=inference_backend
        self.inference_endpoint=inference_endpoint; self.loaded_models=list(models or [])
        self.storage_dir=Path(storage_dir); self.chunk_dir=self.storage_dir/"chunks"; self.chunk_dir.mkdir(parents=True,exist_ok=True)
        self.active=0; self.lock=threading.Lock(); self.started=time.time()
        super().__init__(address,Handler)
    def chunk_path(self,digest):
        if not _SHA.fullmatch(digest): raise ValueError("invalid chunk SHA-256")
        return self.chunk_dir/digest[:2]/digest
    def put_chunk(self,digest,data):
        if len(data)>5*1024*1024: raise ValueError("chunk exceeds 5 MiB limit")
        if hashlib.sha256(data).hexdigest()!=digest: raise ValueError("chunk SHA-256 mismatch")
        target=self.chunk_path(digest); target.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(prefix="chunk.",dir=target.parent)
        try:
            with os.fdopen(fd,"wb") as stream: stream.write(data); stream.flush(); os.fsync(stream.fileno())
            os.replace(tmp,target)
        finally:
            if os.path.exists(tmp): os.unlink(tmp)
        return {"stored":True,"sha256":digest,"size_bytes":len(data)}
    def get_chunk(self,digest):
        path=self.chunk_path(digest)
        data=path.read_bytes()
        if hashlib.sha256(data).hexdigest()!=digest: raise ValueError("stored chunk failed integrity check")
        return data
    def info(self):
        total,free=memory()
        result={"worker_id":self.worker_id,"state":"ready","architecture":platform.machine(),"platform":platform.platform(),
                "cpu_count":cpu_count(),"cpu_percent":cpu_load_percent(),"cache_topology":cache_topology(),"largest_cache_bytes":max([x["size_bytes"] for x in cache_topology()] or [0]),"rtt_ms":getattr(self,"rtt_ms",10.0),"total_memory_bytes":total,"free_memory_bytes":free,
                "active_tasks":self.active,"max_concurrency":self.max_concurrency,"loaded_models":self.loaded_models,
                "locality_group":self.locality_group,"uptime_seconds":round(time.time()-self.started,2),
                "backend":"cpu","cuda_visible_devices":os.environ.get("CUDA_VISIBLE_DEVICES",""),
                "inference_backend":self.inference_backend,"inference_endpoint":self.inference_endpoint}
        if self.advertise_endpoint: result["endpoint"]=self.advertise_endpoint
        return result
class Handler(BaseHTTPRequestHandler):
    server:WorkerServer
    def log_message(self,*args): pass
    def send_json(self,status,value):
        body=canonical(value); self.send_response(status); self.send_header("Content-Type","application/json")
        self.send_header("Content-Length",str(len(body))); self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path in ("/health","/v1/metrics"): self.send_json(200,self.server.info()); return
        if self.path.startswith("/v1/store/chunk/"):
            if not self.server.auth.verify(self.headers,b""): self.send_json(401,{"error":"authentication failed"}); return
            digest=self.path.rsplit("/",1)[-1]
            try:
                data=self.server.get_chunk(digest)
                self.send_json(200,{"sha256":digest,"data_base64":base64.b64encode(data).decode("ascii")})
            except FileNotFoundError: self.send_json(404,{"error":"chunk not found"})
            except Exception as exc: self.send_json(400,{"error":str(exc)})
            return
        self.send_json(404,{"error":"not found"})
    def do_POST(self):
        try:
            n=int(self.headers.get("Content-Length","0"))
            if n<0 or n>8*1024*1024: self.send_json(413,{"error":"request too large"}); return
            body=self.rfile.read(n)
            if not self.server.auth.verify(self.headers,body): self.send_json(401,{"error":"authentication failed"}); return
            task=json.loads(body or b"{}")
        except Exception as exc: self.send_json(400,{"error":str(exc)}); return
        if self.path=="/v1/store/chunk":
            try:
                data=base64.b64decode(task["data_base64"],validate=True)
                self.send_json(201,self.server.put_chunk(task["sha256"],data))
            except Exception as exc: self.send_json(400,{"error":str(exc)})
            return
        if self.path!="/v1/execute": self.send_json(404,{"error":"not found"}); return
        with self.server.lock:
            if self.server.active>=self.server.max_concurrency: self.send_json(429,{"error":"worker busy"}); return
            self.server.active+=1
        start=time.perf_counter()
        try: self.send_json(200,{"ok":True,"worker_id":self.server.worker_id,"result":execute(task),"elapsed_ms":round((time.perf_counter()-start)*1000,3)})
        except Exception as exc: self.send_json(400,{"ok":False,"error":str(exc)})
        finally:
            with self.server.lock: self.server.active-=1
def register_loop(server,controller,key):
    while True:
        try:
            started=time.perf_counter(); request_json(controller.rstrip("/")+"/v1/register",server.info(),key=key,timeout=5)
            server.rtt_ms=round((time.perf_counter()-started)*1000,3)
        except Exception: pass
        time.sleep(15)
def main():
    p=argparse.ArgumentParser(); p.add_argument("--host",default="0.0.0.0"); p.add_argument("--port",type=int,default=8766)
    p.add_argument("--id",default=socket.gethostname()); p.add_argument("--controller"); p.add_argument("--advertise")
    p.add_argument("--key",default=os.environ.get("MF_SHARED_KEY")); p.add_argument("--max-concurrency",type=int,default=4)
    p.add_argument("--locality-group",default="default"); p.add_argument("--inference-backend",choices=("ollama","openai"))
    p.add_argument("--inference-endpoint"); p.add_argument("--model",action="append",default=[])
    p.add_argument("--storage-dir",default=".matrixflow-worker-data"); p.add_argument("--tls-cert"); p.add_argument("--tls-key"); p.add_argument("--client-ca"); a=p.parse_args()
    if not a.key: p.error("set MF_SHARED_KEY (minimum 24 characters)")
    if a.controller and not a.advertise: p.error("--advertise http(s)://REACHABLE_WORKER_ADDRESS:PORT is required with --controller")
    if a.inference_backend and not a.inference_endpoint: p.error("--inference-endpoint is required with --inference-backend")
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    s=WorkerServer((a.host,a.port),a.key,a.id,a.controller,a.max_concurrency,a.locality_group,a.advertise,a.inference_backend,a.inference_endpoint,a.model,a.storage_dir)
    if a.tls_cert or a.tls_key: configure_server_tls(s,a.tls_cert,a.tls_key,a.client_ca)
    if a.controller: threading.Thread(target=register_loop,args=(s,a.controller,a.key),daemon=True).start()
    print(f"MatrixFlow CPU worker {a.id} listening on {a.host}:{a.port}",flush=True); s.serve_forever()
if __name__=="__main__": main()
