#!/usr/bin/env python3
"""Sequential CPU-only Ollama model comparison for a 16-GiB / 4-thread runner."""
import json, os, subprocess, time, urllib.request
from pathlib import Path

BASE = "http://127.0.0.1:11434"
THREADS = int(os.getenv("OLLAMA_NUM_THREADS", "4"))
CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
MODELS = ["qwen3.5:4b", "qwen3:8b", "qwen3.5:9b", "gemma4:12b-it-q4_K_M"]
TOOLS = [{"type":"function","function":{"name":"get_runner_status",
"description":"Return the runner's basic status when asked.",
"parameters":{"type":"object","properties":{"detail":{"type":"string"}},"required":["detail"]}}}]
TASKS = [
 ("arithmetic","What is 19 + 23? Reply with only the number.",["42"]),
 ("logic","All daxes are wugs. No wugs are zims. Can any dax be a zim? Answer yes or no and briefly explain.",["no"]),
 ("engineering","In one sentence, explain why blocking matrix multiplication improves CPU cache reuse.",["cache"])
]
def post(path,payload,timeout=900):
 req=urllib.request.Request(BASE+path,data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
 with urllib.request.urlopen(req,timeout=timeout) as r: return json.loads(r.read())
def benchmark(model):
 out={"model":model,"threads":THREADS,"context":CTX}
 try:
  subprocess.run(["ollama","pull",model],check=True,timeout=1800)
  post("/api/chat",{"model":model,"messages":[{"role":"user","content":"Reply OK."}],"stream":False,"keep_alive":-1,"options":{"num_ctx":CTX,"num_thread":THREADS,"num_predict":16}})
  tests=[]; rates=[]
  for name,prompt,expected in TASKS:
   t=time.perf_counter()
   r=post("/api/chat",{"model":model,"messages":[{"role":"user","content":prompt}],"stream":False,"keep_alive":-1,"options":{"num_ctx":CTX,"num_thread":THREADS,"num_predict":96}})
   msg=r.get("message",{}).get("content",""); n=r.get("eval_count",0); ns=r.get("eval_duration",0)
   rate=round(n/(ns/1e9),2) if ns else None
   if rate: rates.append(rate)
   tests.append({"test":name,"wall_seconds":round(time.perf_counter()-t,2),"tokens":n,"tokens_per_second":rate,"response":msg[:1200],"passed":all(x in msg.lower() for x in expected)})
  t=time.perf_counter()
  r=post("/api/chat",{"model":model,"messages":[{"role":"user","content":"Call get_runner_status with detail set to cpu inventory. Do not answer normally."}],"tools":TOOLS,"stream":False,"keep_alive":-1,"options":{"num_ctx":CTX,"num_thread":THREADS,"num_predict":128}})
  msg=r.get("message",{}); calls=msg.get("tool_calls",[])
  out.update({"generation_tests":tests,"mean_tokens_per_second":round(sum(rates)/len(rates),2) if rates else 0,
   "tool_call":{"passed":bool(calls),"wall_seconds":round(time.perf_counter()-t,2),"calls":calls,"assistant_text":msg.get("content","")[:1000]}})
 except Exception as e: out["error"]=repr(e)
 finally:
  try: post("/api/generate",{"model":model,"prompt":"","keep_alive":0},30)
  except Exception: pass
  subprocess.run(["ollama","rm",model],capture_output=True,text=True,timeout=180)
 return out
def main():
 Path("runner-inventory").mkdir(exist_ok=True)
 report={"runner_profile":{"threads":THREADS,"context":CTX,"memory_target_gib":16,"execution":"CPU-only; one model loaded at a time"},"method":"Short smoke benchmark, not a standardized intelligence leaderboard.","models":[]}
 for model in MODELS:
  print("Benchmarking "+model,flush=True)
  item=benchmark(model); report["models"].append(item)
  Path("runner-inventory/model-benchmark-progress.json").write_text(json.dumps(report,indent=2))
  print(json.dumps(item,indent=2),flush=True)
 viable=[m for m in report["models"] if not m.get("error")]
 def score(m):
  return (sum(bool(t.get("passed")) for t in m.get("generation_tests",[])),int(m.get("tool_call",{}).get("passed",False)),m.get("mean_tokens_per_second",0))
 best=max(viable,key=score) if viable else None
 report["selection"]={"model":best["model"] if best else None,"reason":"Most passed smoke tests, then tool-call success, then measured speed."}
 Path("runner-inventory/model-benchmark.json").write_text(json.dumps(report,indent=2))
 lines=["# MatrixFlow CPU model comparison","","CPU threads: "+str(THREADS),"Context: "+str(CTX),"CPU-only; one model at a time.","","| Model | Smoke tests | Tool call | Mean tok/s |","|---|---:|---:|---:|"]
 for m in report["models"]:
  passed=sum(bool(t.get("passed")) for t in m.get("generation_tests",[]))
  lines.append("| "+m["model"]+" | "+str(passed)+"/3 | "+("PASS" if m.get("tool_call",{}).get("passed") else "FAIL")+" | "+str(m.get("mean_tokens_per_second","—"))+" |")
 lines += ["","## Selected API model","",str(report["selection"]["model"]),"","This compact test is not a comprehensive measure of intelligence or coding ability. Full outputs are in model-benchmark.json."]
 Path("runner-inventory/model-benchmark.md").write_text("\n".join(lines)+"\n")
 if best:
  with open(os.environ["GITHUB_ENV"],"a") as f: f.write("MODEL="+best["model"]+"\n")
 with open(os.environ["GITHUB_STEP_SUMMARY"],"a") as f: f.write("\n".join(lines)+"\n")
 print(json.dumps(report["selection"]),flush=True)
 if not best: raise SystemExit("No candidate completed successfully")
if __name__=="__main__": main()
