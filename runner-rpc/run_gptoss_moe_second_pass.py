#!/usr/bin/env python3
"""Second-pass GPT-OSS MoE and Ling MoE tool-call benchmark."""
import json, os, pathlib, subprocess, time, urllib.request, re

OUT=pathlib.Path("matrixflow-gptoss-results"); OUT.mkdir(exist_ok=True)
BIN=os.environ["LLAMA_SERVER"]; PORT=8080; THREADS=min(4,os.cpu_count() or 4)
MODELS=[
 {"name":"gpt-oss-20B-MXFP4-low-reasoning","hf":"ggml-org/gpt-oss-20b-GGUF:MXFP4","reasoning_effort":"low","family":"MoE 20.9B total / 3.6B active"},
 {"name":"Ling-3.0-tiny-MoE-Q4_K_M-control","hf":"inclusionAI/Ling-3.0-tiny-GGUF:Q4_K_M","reasoning_effort":None,"family":"MoE 7.9B total / 1.3B active"}
]
TOOLS=[
 {"type":"function","function":{"name":"get_weather","description":"Get current weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"},"units":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city","units"],"additionalProperties":False}}},
 {"type":"function","function":{"name":"create_github_issue","description":"Create a GitHub issue. Do not claim it was created.","parameters":{"type":"object","properties":{"repo":{"type":"string"},"title":{"type":"string"},"body":{"type":"string"}},"required":["repo","title","body"],"additionalProperties":False}}},
 {"type":"function","function":{"name":"calculator","description":"Evaluate arithmetic.","parameters":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"],"additionalProperties":False}}},
 {"type":"function","function":{"name":"search_web","description":"Search the web for current information.","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"],"additionalProperties":False}}}
]
CASES=[
 {"id":"weather","prompt":"Call get_weather for Melbourne, units celsius. Return only the tool call.","tool":"get_weather","args":{"city":"Melbourne","units":"celsius"}},
 {"id":"github_issue","prompt":"Prepare a GitHub issue using create_github_issue: repo pirateal/MatrixFlow; title CPU model test; body Verify OpenAI-compatible tool calling. Do not claim it was created.","tool":"create_github_issue","args":{"repo":"pirateal/MatrixFlow","title":"CPU model test","body":"Verify OpenAI-compatible tool calling."}},
 {"id":"calculator","prompt":"Use calculator with expression (17 * 23) + 5. Return only the tool call.","tool":"calculator","args":{"expression":"(17 * 23) + 5"}},
 {"id":"web_search","prompt":"Use search_web to search for the latest stable Python release. Do not guess.","tool":"search_web","args":{"query_contains":"Python"}},
 {"id":"no_tool","prompt":"Say hello in one short sentence. Do not call any tools.","tool":None,"args":{}}
]
def call(path,payload=None,timeout=300):
 data=None if payload is None else json.dumps(payload).encode()
 req=urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",data=data,headers={"Content-Type":"application/json"} if data else {})
 with urllib.request.urlopen(req,timeout=timeout) as r:return json.loads(r.read())
def rss(pid):
 try:
  m=re.search(r"VmRSS:\\s+(\\d+)",pathlib.Path(f"/proc/{pid}/status").read_text())
  return int(m.group(1)) if m else 0
 except:return 0
def main():
 report={"runner":{"arch":os.uname().machine,"cpus":os.cpu_count(),"threads":THREADS,"meminfo":pathlib.Path("/proc/meminfo").read_text().splitlines()[0]},"models":[]}
 for model in MODELS:
  row={**model,"cases":[]}; log=open(OUT/(model["name"]+".log"),"w"); proc=None; t0=time.perf_counter()
  cmd=[BIN,"-hf",model["hf"],"--host","127.0.0.1","--port",str(PORT),"--threads",str(THREADS),"--threads-batch",str(THREADS),"--ctx-size","1024","--batch-size","128","--ubatch-size","128","--jinja","--no-webui"]
  try:
   proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   for _ in range(900):
    if proc.poll() is not None: raise RuntimeError(f"llama-server exited {proc.returncode}")
    try:call("/health",timeout=3);break
    except Exception:time.sleep(2)
   else:raise TimeoutError("server did not become healthy")
   row["load_seconds"]=round(time.perf_counter()-t0,2); row["rss_kib"]=rss(proc.pid)
   for c in CASES:
    p={"model":"local","messages":[{"role":"system","content":"You are an accurate tool-calling assistant. Use tools when asked; do not invent results."},{"role":"user","content":c["prompt"]}],"tools":TOOLS,"tool_choice":"auto","parallel_tool_calls":False,"temperature":0,"max_tokens":320,"stream":False}
    if model["reasoning_effort"]:p["reasoning_effort"]=model["reasoning_effort"]
    start=time.perf_counter(); obj=call("/v1/chat/completions",p); elapsed=time.perf_counter()-start
    msg=obj["choices"][0]["message"]; calls=msg.get("tool_calls") or []; name=calls[0]["function"]["name"] if calls else None
    args=json.loads(calls[0]["function"].get("arguments","{}")) if calls else {}
    ok=name==c["tool"]
    if ok and name:
     for k,v in c["args"].items():
      ok=ok and ((v.lower() in str(args.get("query","")).lower()) if k=="query_contains" else args.get(k)==v)
    usage=obj.get("usage",{}); toks=int(usage.get("completion_tokens",0))
    result={"id":c["id"],"pass":bool(ok),"tool":name,"arguments":args,"elapsed_seconds":round(elapsed,3),"completion_tokens":toks,"tokens_per_second":round(toks/elapsed,2) if elapsed else 0,"finish_reason":obj["choices"][0].get("finish_reason"),"content":msg.get("content")}
    row["cases"].append(result); print(json.dumps({"model":model["name"],**result}),flush=True)
   row["passed"]=sum(x["pass"] for x in row["cases"]); row["total"]=len(CASES); row["avg_tool_case_tps"]=round(sum(x["tokens_per_second"] for x in row["cases"] if x["id"]!="no_tool")/4,2); row["status"]="completed"
  except Exception as e:
   row["status"]="failed";row["error"]=repr(e);row["log_tail"]=pathlib.Path(OUT/(model["name"]+".log")).read_text(errors="replace")[-5000:]
  finally:
   if proc and proc.poll() is None:proc.terminate();proc.wait(timeout=20)
   log.close();report["models"].append(row);(OUT/"results.json").write_text(json.dumps(report,indent=2));time.sleep(3)
 lines=["# GPT-OSS / MoE second-pass tool-call benchmark","",f"Runner: {report['runner']}","", "| Model | Status | Tool cases | Avg tool-case output tok/s | Load s | RSS KiB |","|---|---:|---:|---:|---:|---:|"]
 for m in report["models"]:lines.append(f"| {m['name']} | {m['status']} | {m.get('passed',0)}/{m.get('total',5)} | {m.get('avg_tool_case_tps','—')} | {m.get('load_seconds','—')} | {m.get('rss_kib','—')} |")
 lines += ["","## Detailed cases",""]
 for m in report["models"]:
  lines.append("### "+m["name"])
  for c in m.get("cases",[]):lines.append(f"- {'PASS' if c['pass'] else 'FAIL'} {c['id']}: {c['tool']} {c['arguments']} — {c['tokens_per_second']} tok/s, finish={c['finish_reason']}")
  lines.append("")
 lines += ["Method: one Ubuntu 24.04 runner, CPU only, four threads, 1024 context, 320-token generation cap. GPT-OSS uses reasoning_effort=low. Five deterministic OpenAI-compatible tool/no-tool cases. This is a smoke test, not BFCL."]
 (OUT/"report.md").write_text("\n".join(lines));print("\n"+(OUT/"report.md").read_text(),flush=True)
if __name__=="__main__":main()
