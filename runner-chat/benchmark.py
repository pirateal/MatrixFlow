#!/usr/bin/env python3
"""Short CPU Ollama throughput and function/tool-calling smoke test."""
import json, os, time, urllib.request
BASE="http://127.0.0.1:11434"
MODEL=os.environ["MODEL"]
THREADS=int(os.environ["OLLAMA_NUM_THREADS"])
CTX=int(os.environ["OLLAMA_NUM_CTX"])
def post(path,payload):
    req=urllib.request.Request(BASE+path,data=json.dumps(payload).encode(),
        headers={"Content-Type":"application/json"})
    with urllib.request.urlopen(req,timeout=900) as r: return json.loads(r.read())
results={"model":MODEL,"threads":THREADS,"context":CTX}
prompt="Explain in one short sentence why CPU cache locality matters for matrix multiplication."
t=time.perf_counter()
try:
    r=post("/api/generate",{"model":MODEL,"prompt":prompt,"stream":False,"keep_alive":-1,
        "options":{"num_ctx":CTX,"num_thread":THREADS,"num_predict":128}})
    elapsed=time.perf_counter()-t
    n=r.get("eval_count",0); ns=r.get("eval_duration",0)
    results["generation"]={"prompt_tokens":r.get("prompt_eval_count"),"generated_tokens":n,
        "wall_seconds":round(elapsed,3),"generation_tokens_per_second":round(n/(ns/1e9),2) if ns else None,
        "response":r.get("response","")}
except Exception as e: results["generation_error"]=str(e)
tools=[{"type":"function","function":{"name":"get_runner_status",
    "description":"Return the runner's basic status when asked.",
    "parameters":{"type":"object","properties":{"detail":{"type":"string"}},
                  "required":["detail"]}}}]
try:
    t=time.perf_counter()
    r=post("/api/chat",{"model":MODEL,"messages":[{"role":"user",
        "content":"Call get_runner_status with detail set to cpu inventory. Do not answer normally."}],
        "tools":tools,"stream":False,"keep_alive":-1,
        "options":{"num_ctx":CTX,"num_thread":THREADS,"num_predict":128}})
    msg=r.get("message",{})
    results["tool_call_test"]={"wall_seconds":round(time.perf_counter()-t,3),
        "tool_calls":msg.get("tool_calls",[]),"passed":bool(msg.get("tool_calls")),
        "assistant_text":msg.get("content","")}
except Exception as e: results["tool_call_error"]=str(e)
os.makedirs("runner-inventory",exist_ok=True)
with open("runner-inventory/ollama-benchmark.json","w") as f: json.dump(results,f,indent=2)
with open("runner-inventory/ollama-benchmark.md","w") as f:
    f.write("# Ollama CPU benchmark\\n\\n\x60\x60\x60json\\n"+json.dumps(results,indent=2)+"\\n\x60\x60\x60\\n")
print(json.dumps(results,indent=2))
