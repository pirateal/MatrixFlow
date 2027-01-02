"""Benchmark sequential versus concurrent requests through real CPU Ollama replicas."""
import json,os,time
from concurrent.futures import ThreadPoolExecutor
from .protocol import request_json
from .adapters import ollama_chat
def main():
    base=os.environ.get("MF_CONTROLLER","http://127.0.0.1:8765")
    key=os.environ["MF_SHARED_KEY"]; model=os.environ.get("MF_MODEL","qwen2.5:0.5b")
    deadline=time.time()+90; workers=[]; replicas=[]
    while time.time()<deadline:
        workers=request_json(base+"/v1/workers").get("workers",[])
        replicas=[w for w in workers if model in w.get("loaded_models",[]) and w.get("inference_backend")=="ollama"]
        if len(replicas)>=2: break
        time.sleep(2)
    else: raise RuntimeError(f"expected two registered replicas, found {len(replicas)}")
    # Warm both independent model processes before comparing routing modes.
    for replica in replicas:
        ollama_chat(replica["inference_endpoint"],model,[{"role":"user","content":"Reply with READY."}],
                    timeout=240,options={"num_predict":8})
    def ask(i):
        return request_json(base+"/v1/infer",{"model":model,
            "messages":[{"role":"user","content":f"Reply with the word READY and the number {i}."}],
            "options":{"num_predict":32},"timeout":240},key=key,timeout=250)
    sequential_start=time.monotonic()
    sequential=[ask(1),ask(2)]
    sequential_elapsed=time.monotonic()-sequential_start
    parallel_start=time.monotonic()
    with ThreadPoolExecutor(max_workers=2) as pool:
        concurrent=list(pool.map(ask,[3,4]))
    parallel_elapsed=time.monotonic()-parallel_start
    parallel_nodes={r["worker_id"] for r in concurrent}
    texts=[r["response"].get("message",{}).get("content","") for r in sequential+concurrent]
    if len(parallel_nodes)<2: raise AssertionError(f"concurrent requests did not spread across replicas: {parallel_nodes}")
    if not all(t.strip() for t in texts): raise AssertionError("model returned an empty response")
    print(json.dumps({"status":"PASS","model":model,"registered_replicas":len(replicas),
        "sequential_workers":[r["worker_id"] for r in sequential],
        "concurrent_request_workers":sorted(parallel_nodes),
        "sequential_two_request_seconds":round(sequential_elapsed,3),
        "concurrent_two_request_seconds":round(parallel_elapsed,3),
        "sequential_requests_per_second":round(2/sequential_elapsed,3),
        "concurrent_requests_per_second":round(2/parallel_elapsed,3),
        "throughput_ratio":round(sequential_elapsed/parallel_elapsed,3),
        "responses":texts},sort_keys=True))
if __name__=="__main__": main()
