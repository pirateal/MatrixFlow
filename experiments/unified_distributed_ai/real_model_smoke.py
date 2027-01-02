"""Smoke-test a real local Ollama model through MatrixFlow replica routing."""
import json,os,sys,time
from concurrent.futures import ThreadPoolExecutor
from .protocol import request_json
def main():
    base=os.environ.get("MF_CONTROLLER","http://127.0.0.1:8765")
    key=os.environ["MF_SHARED_KEY"]; model=os.environ.get("MF_MODEL","qwen2.5:0.5b")
    deadline=time.time()+90; workers=[]
    while time.time()<deadline:
        workers=request_json(base+"/v1/workers").get("workers",[])
        replicas=[w for w in workers if model in w.get("loaded_models",[])]
        if len(replicas)>=2: break
        time.sleep(2)
    else: raise RuntimeError(f"expected two registered replicas, found {len(replicas)}")
    def ask(i):
        return request_json(base+"/v1/infer",{"model":model,"messages":[{"role":"user","content":f"Reply with the word READY and the number {i}."}],"options":{"num_predict":32},"timeout":240},key=key,timeout=250)
    started=time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool: responses=list(pool.map(ask,[1,2]))
    elapsed=time.monotonic()-started
    nodes={r["worker_id"] for r in responses}
    texts=[r["response"].get("message",{}).get("content","") for r in responses]
    if len(nodes)<2: raise AssertionError(f"concurrent requests did not spread across replicas: {nodes}")
    if not all(t.strip() for t in texts): raise AssertionError("model returned an empty response")
    print(json.dumps({"status":"PASS","model":model,"registered_replicas":len(replicas),"concurrent_request_workers":sorted(nodes),"elapsed_seconds":round(elapsed,3),"responses":texts},sort_keys=True))
if __name__=="__main__": main()
