#!/usr/bin/env python3
"""MatrixFlow CPU inference replica pool, throughput benchmark, and streaming chat gateway."""
import argparse, concurrent.futures, json, os, pathlib, re, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

def request_json(url, payload=None, timeout=900):
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type":"application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def stream_benchmark(url, model):
    payload={"model":model,"prompt":"Explain how CPU cache locality affects matrix multiplication. Be concise.","stream":True,"keep_alive":-1,"options":{"num_ctx":4096,"num_predict":64,"num_thread":max(1,os.cpu_count() or 1)}}
    req=urllib.request.Request(url.rstrip("/")+"/api/generate",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
    start=time.perf_counter(); count=0; eval_count=0; eval_ns=0
    with urllib.request.urlopen(req,timeout=900) as r:
        for line in r:
            if not line.strip(): continue
            item=json.loads(line)
            if item.get("response"): count+=1
            if item.get("done"):
                eval_count=item.get("eval_count",count); eval_ns=item.get("eval_duration",0)
    elapsed=time.perf_counter()-start
    tps=eval_count/(eval_ns/1e9) if eval_ns else eval_count/max(elapsed,1e-9)
    return {"tokens":eval_count,"elapsed_seconds":round(elapsed,3),"generation_tokens_per_second":round(tps,3)}

def wait_for_nodes(count, timeout=1800):
    token=os.environ["GH_TOKEN"]; repo=os.environ["GH_REPOSITORY"]; run=os.environ["GH_RUN_ID"]
    api=f"https://api.github.com/repos/{repo}/actions/runs/{run}/artifacts?per_page=100"
    wanted={f"mf-ai-node-{i}" for i in range(count)}; end=time.monotonic()+timeout
    while time.monotonic()<end:
        req=urllib.request.Request(api,headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"})
        with urllib.request.urlopen(req,timeout=30) as r: artifacts=json.load(r).get("artifacts",[])
        found={x["name"] for x in artifacts if not x.get("expired")}
        if wanted<=found: return
        print("Waiting for inference nodes:",sorted(wanted-found),flush=True); time.sleep(5)
    raise TimeoutError("Not all CPU nodes published their endpoints")

def load_urls(path):
    urls=json.load(open(path))
    if not isinstance(urls,list) or not urls: raise ValueError("No worker URLs")
    return urls

class Gateway(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args): print("cluster-gateway:",fmt%args,flush=True)
    def send_json(self,status,obj):
        b=json.dumps(obj).encode(); self.send_response(status); self.send_header("Content-Type","application/json"); self.send_header("Content-Length",str(len(b))); self.send_header("Cache-Control","no-store"); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path=="/health": return self.send_json(200,{"ok":True,"model":MODEL,"nodes":len(URLS),"architecture":"replicated_cpu_inference_pool"})
        if self.path=="/api/models": return self.send_json(200,{"model":MODEL,"nodes":len(URLS),"routing":"round-robin"})
        if self.path=="/":
            b=WEB.read_bytes(); self.send_response(200); self.send_header("Content-Type","text/html; charset=utf-8"); self.send_header("Content-Length",str(len(b))); self.end_headers(); return self.wfile.write(b)
        self.send_error(404)
    def do_POST(self):
        global NEXT
        if self.path!="/api/chat": return self.send_error(404)
        try:
            n=int(self.headers.get("Content-Length","0")); body=json.loads(self.rfile.read(n))
            if not isinstance(body.get("messages"),list) or not body["messages"]: return self.send_json(400,{"error":"messages required"})
            with LOCK: idx=NEXT%len(URLS); NEXT+=1
            payload={"model":MODEL,"messages":body["messages"],"stream":True,"keep_alive":-1,"options":{"num_ctx":4096,"num_thread":max(1,os.cpu_count() or 1)}}
            req=urllib.request.Request(URLS[idx].rstrip("/")+"/api/chat",data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(req,timeout=1800) as upstream:
                self.send_response(200); self.send_header("Content-Type","text/event-stream; charset=utf-8"); self.send_header("Cache-Control","no-cache"); self.send_header("X-Accel-Buffering","no"); self.end_headers()
                for raw in upstream:
                    if not raw.strip(): continue
                    item=json.loads(raw); chunk=item.get("message",{}).get("content","")
                    if chunk: self.wfile.write(("data: "+json.dumps({"token":chunk},ensure_ascii=False)+"\n\n").encode()); self.wfile.flush()
                    if item.get("done"): self.wfile.write(b'data: {"done":true}\n\n'); self.wfile.flush(); break
        except Exception as e:
            print("gateway-error:",repr(e),flush=True)
            try: self.send_json(502,{"error":str(e)})
            except Exception: pass

def main():
    p=argparse.ArgumentParser(); s=p.add_subparsers(dest="cmd",required=True)
    q=s.add_parser("wait"); q.add_argument("--output",required=True)
    q=s.add_parser("endpoints"); q.add_argument("--directory",required=True); q.add_argument("--output",required=True)
    q=s.add_parser("benchmark"); q.add_argument("--urls",required=True); q.add_argument("--model",required=True); q.add_argument("--output",required=True)
    q=s.add_parser("serve"); q.add_argument("--urls",required=True); q.add_argument("--model",required=True); q.add_argument("--web",required=True)
    a=p.parse_args()
    if a.cmd=="wait":
        count=int(os.environ.get("NODE_COUNT","4")); wait_for_nodes(count); pathlib.Path(a.output).write_text("[]"); return
    if a.cmd=="endpoints":
        root=pathlib.Path(a.directory); urls=[]
        for f in sorted(root.glob("mf-ai-node-*/worker-url.txt")):
            u=f.read_text().strip()
            if re.fullmatch(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com",u): urls.append(u)
        if len(urls)<2: raise SystemExit(f"Expected >=2 nodes, found {len(urls)}")
        pathlib.Path(a.output).write_text(json.dumps(urls,indent=2)); print("Discovered nodes:",len(urls)); return
    if a.cmd=="benchmark":
        urls=load_urls(a.urls); print("Individual node benchmark starting",flush=True)
        individual=[]
        for i,u in enumerate(urls):
            result=stream_benchmark(u,a.model); individual.append({"node":i,**result}); print(individual[-1],flush=True)
        print("Concurrent all-node benchmark starting",flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(urls)) as ex:
            futures=[ex.submit(stream_benchmark,u,a.model) for u in urls]
            concurrent_results=[f.result() for f in futures]
        aggregate=sum(x["generation_tokens_per_second"] for x in concurrent_results)
        report={"model":a.model,"nodes":len(urls),"architecture":"replicated model; concurrent request-level distribution, not tensor/layer sharding","individual":individual,"concurrent":concurrent_results,"aggregate_concurrent_tokens_per_second":round(aggregate,3)}
        pathlib.Path(a.output).write_text(json.dumps(report,indent=2)); return
    if a.cmd=="serve":
        global URLS,MODEL,WEB,NEXT,LOCK
        URLS=load_urls(a.urls); MODEL=a.model; WEB=pathlib.Path(a.web); NEXT=0; LOCK=threading.Lock()
        print(f"Serving {MODEL} across {len(URLS)} CPU replicas",flush=True)
        ThreadingHTTPServer(("0.0.0.0",8080),Gateway).serve_forever()
if __name__=="__main__": main()
