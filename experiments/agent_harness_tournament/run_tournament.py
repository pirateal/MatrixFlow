#!/usr/bin/env python3
"""Compare coding-agent harnesses against CPU Ollama models on identical tasks."""
import json, os, pathlib, subprocess, sys, time, urllib.request
OUT=pathlib.Path("tournament-results"); OUT.mkdir(exist_ok=True)
WORK=pathlib.Path("tournament-work"); API="http://127.0.0.1:11434"
MODELS=["qwen2.5-coder:3b","qwen3.5:4b","qwen2.5-coder:7b","qwen3:4b"]
AGENTS=["aider","opencode","claude-code"]
TASK="""In this empty Python project, create calculator.py and test_calculator.py.
Implement add(a,b), subtract(a,b), multiply(a,b), and divide(a,b). Division by zero must raise
ZeroDivisionError. Add at least 8 pytest tests covering positive, negative, decimal, zero and
division-by-zero cases. Use only the Python standard library and pytest. Run python -m pytest -q
and fix every failure. Leave both files in the current directory. Do not use the network."""
def run(cmd,cwd,env,timeout=420):
 t=time.perf_counter()
 try: p=subprocess.run(cmd,cwd=cwd,env=env,text=True,capture_output=True,timeout=timeout); timed=False
 except subprocess.TimeoutExpired as e:
  def dec(v): return v.decode("utf-8","replace") if isinstance(v,bytes) else (v or "")
  p=subprocess.CompletedProcess(cmd,124,dec(e.stdout),dec(e.stderr)); timed=True
 return p,round(time.perf_counter()-t,2),timed
def post(body,timeout=300):
 req=urllib.request.Request(API+"/api/chat",data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
 with urllib.request.urlopen(req,timeout=timeout) as r: return json.loads(r.read())
def probe(model):
 tool=[{"type":"function","function":{"name":"write_file","description":"Create a file with exact content.",
 "parameters":{"type":"object","required":["path","content"],"properties":{"path":{"type":"string"},"content":{"type":"string"}}}}}]
 try:
  r=post({"model":model,"messages":[{"role":"user","content":"Call write_file with path probe.txt and content TOOL_CALL_OK. Do not describe it."}],
   "tools":tool,"stream":False,"options":{"num_ctx":8192,"num_predict":128,"num_gpu":0}},240)
  calls=(r.get("message") or {}).get("tool_calls") or []
  return {"tool_call_count":len(calls),"structured_tool_call":bool(calls),"tool_calls":calls,
          "text":(r.get("message") or {}).get("content","")[:600]}
 except Exception as e: return {"error":repr(e),"structured_tool_call":False}
def env_for(model):
 e=os.environ.copy()
 e.update({"CUDA_VISIBLE_DEVICES":"","OLLAMA_API_BASE":API,"OLLAMA_API_KEY":"ollama",
 "OLLAMA_CONTEXT_LENGTH":"65536","AIDER_ANALYTICS":"false","AIDER_CHECK_UPDATE":"false",
 "ANTHROPIC_BASE_URL":API,"ANTHROPIC_AUTH_TOKEN":"ollama","ANTHROPIC_API_KEY":"",
 "ANTHROPIC_MODEL":model,"ANTHROPIC_DEFAULT_OPUS_MODEL":model,
 "ANTHROPIC_DEFAULT_SONNET_MODEL":model,"ANTHROPIC_DEFAULT_HAIKU_MODEL":model,
 "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC":"1","NO_COLOR":"1"})
 return e
def main():
 inv={"python":sys.version,"cpu":subprocess.run(["lscpu"],capture_output=True,text=True).stdout,
 "memory":subprocess.run(["free","-b"],capture_output=True,text=True).stdout,
 "gpu":subprocess.run(["bash","-lc","nvidia-smi 2>&1 || echo no-nvidia-smi"],capture_output=True,text=True).stdout,
 "ollama":subprocess.run(["ollama","--version"],capture_output=True,text=True).stdout.strip(),
 "aider":subprocess.run(["aider","--version"],capture_output=True,text=True).stdout.strip(),
 "opencode":subprocess.run(["opencode","--version"],capture_output=True,text=True).stdout.strip(),
 "claude":subprocess.run(["claude","--version"],capture_output=True,text=True).stdout.strip()}
 (OUT/"hardware.json").write_text(json.dumps(inv,indent=2))
 summary={"cpu_only":True,"task":TASK,"models":[]}; (OUT/"results.json").write_text(json.dumps(summary,indent=2))
 for model in MODELS:
  m={"model":model,"agents":[]}; summary["models"].append(m); print("PULL "+model,flush=True)
  p,elapsed,timed=run(["ollama","pull",model],pathlib.Path("."),os.environ.copy(),1800)
  m["pull"]={"seconds":elapsed,"exit":p.returncode,"timed_out":timed,"tail":(p.stdout+p.stderr)[-1500:]}
  if p.returncode:
   m["status"]="pull_failed"; (OUT/"results.json").write_text(json.dumps(summary,indent=2)); continue
  try:
   r=post({"model":model,"messages":[{"role":"user","content":"Write a one-line Python add(a,b) function."}],
    "stream":False,"options":{"num_ctx":8192,"num_predict":128,"num_gpu":0}})
   pc=r.get("prompt_eval_count",0) or 0; ec=r.get("eval_count",0) or 0
   pd=r.get("prompt_eval_duration",0) or 0; ed=r.get("eval_duration",0) or 0
   m["inference"]={"prompt_tokens":pc,"completion_tokens":ec,"prompt_tps":round(pc/(pd/1e9),2) if pd else None,
    "generation_tps":round(ec/(ed/1e9),2) if ed else None,"wall_seconds":round((r.get("total_duration",0) or 0)/1e9,2)}
  except Exception as e: m["inference_error"]=repr(e)
  m["native_tool_probe"]=probe(model); print("MODEL "+model+" tool_call="+str(m["native_tool_probe"].get("structured_tool_call")),flush=True)
  for agent in AGENTS:
   d=WORK/model.replace(":","_")/agent; d.mkdir(parents=True,exist_ok=True); env=env_for(model)
   (d/"task_prompt.txt").write_text(TASK)
   if agent=="aider":
    (d/"calculator.py").touch(); (d/"test_calculator.py").touch()
    cmd=["aider","--model","ollama_chat/"+model,"--edit-format","diff","--yes","--auto-test","--test-cmd","python -m pytest -q","--no-auto-commits",
     "--no-git","--no-check-update","--no-show-model-warnings","--map-tokens","0",
     "--message-file","task_prompt.txt","--file","calculator.py","--file","test_calculator.py"]
   elif agent=="opencode":
    cfg={"$schema":"https://opencode.ai/config.json","provider":{"ollama":{"npm":"@ai-sdk/openai-compatible",
     "name":"Ollama","options":{"baseURL":API+"/v1"},"models":{model:{"name":model,"limit":{"context":65536,"output":4096}}}}},
     "model":"ollama/"+model}
    (d/"opencode.json").write_text(json.dumps(cfg))
    cmd=["opencode","run","--auto","--model","ollama/"+model,"--format","json","--title","MatrixFlow CPU harness test",TASK]
   else:
    cmd=["claude","-p","--model",model,"--max-turns","6","--output-format","json","--dangerously-skip-permissions",TASK]
   print("START "+model+" / "+agent,flush=True)
   p,elapsed,timed=run(cmd,d,env,480 if agent=="claude-code" else 240)
   def as_text(v): return v.decode("utf-8","replace") if isinstance(v,bytes) else (v or "")
   stdout=as_text(p.stdout); stderr=as_text(p.stderr)
   (d/"agent_stdout.log").write_text(stdout); (d/"agent_stderr.log").write_text(stderr)
   files={f:(d/f).is_file() and (d/f).stat().st_size>0 for f in ["calculator.py","test_calculator.py"]}
   test=subprocess.run([sys.executable,"-m","pytest","-q"],cwd=d,capture_output=True,text=True,timeout=120)
   result={"agent":agent,"elapsed_seconds":elapsed,"exit_code":p.returncode,"timed_out":timed,
    "files":files,"files_pass":all(files.values()),"pytest_exit":test.returncode,"pytest_pass":test.returncode==0,
    "pytest_stdout":test.stdout[-3000:],"pytest_stderr":test.stderr[-2000:],
    "stdout_tail":stdout[-3500:],"stderr_tail":stderr[-2000:]}
   m["agents"].append(result); m["tasks_passed"]=sum(x["files_pass"] and x["pytest_pass"] for x in m["agents"])
   (OUT/"results.json").write_text(json.dumps(summary,indent=2))
   print("DONE "+model+" / "+agent+" pass="+str(result["files_pass"] and result["pytest_pass"])+" "+str(elapsed)+"s",flush=True)
  m["status"]="completed"; (OUT/"results.json").write_text(json.dumps(summary,indent=2))
  subprocess.run(["ollama","stop",model],capture_output=True); subprocess.run(["ollama","rm",model],capture_output=True)
 (OUT/"results.json").write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2)); return 0
if __name__=="__main__": raise SystemExit(main())
