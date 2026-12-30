#!/usr/bin/env python3
"""Single-host CPU tool-call tournament for MatrixFlow (16 GiB RAM ceiling)."""
import json, os, subprocess, time, urllib.request, urllib.error, pathlib, re, signal

OUT = pathlib.Path("matrixflow-toolcall-results")
OUT.mkdir(exist_ok=True)
SERVER = pathlib.Path("/tmp/mf-llama-server")
PORT = 8080
THREADS = min(4, os.cpu_count() or 4)
CTX = 1024

MODELS = [
    {"name":"LFM2.5-1.2B-Instruct-Q4_K_M","hf":"LiquidAI/LFM2.5-1.2B-Instruct-GGUF:Q4_K_M","family":"hybrid recurrent-attention","role":"LFM baseline"},
    {"name":"Nexus-TinyFunction-1.2B-v2-Q4_K_M","hf":"nexus-syntegra/Nexus-TinyFunction-1.2B-v2.0-GGUF:Q4_K_M","family":"LFM2.5 fine-tune","role":"tool-specialist"},
    {"name":"Granite-4.2-3B-Q4_K_M","hf":"ibm-granite/granite-4.2-3b-GGUF:Q4_K_M","family":"dense","role":"tool-calling baseline"},
    {"name":"Ling-3.0-tiny-MoE-Q4_K_M","hf":"inclusionAI/Ling-3.0-tiny-GGUF:Q4_K_M","family":"MoE 7.9B / 1.3B active","role":"compact MoE"},
    {"name":"gpt-oss-20B-MXFP4","hf":"ggml-org/gpt-oss-20b-GGUF:MXFP4","family":"MoE 20.9B / 3.6B active","role":"large MoE"}
]

TOOLS = [
 {"type":"function","function":{"name":"get_weather","description":"Get current weather for a city.","parameters":{"type":"object","properties":{"city":{"type":"string"},"units":{"type":"string","enum":["celsius","fahrenheit"]}},"required":["city","units"],"additionalProperties":False}}},
 {"type":"function","function":{"name":"create_github_issue","description":"Create an issue in a GitHub repository.","parameters":{"type":"object","properties":{"repo":{"type":"string"},"title":{"type":"string"},"body":{"type":"string"}},"required":["repo","title","body"],"additionalProperties":False}}},
 {"type":"function","function":{"name":"calculator","description":"Evaluate a basic arithmetic expression.","parameters":{"type":"object","properties":{"expression":{"type":"string"}},"required":["expression"],"additionalProperties":False}}},
 {"type":"function","function":{"name":"search_web","description":"Search the web for current information.","parameters":{"type":"object","properties":{"query":{"type":"string"}},"required":["query"],"additionalProperties":False}}}
]

CASES = [
 {"id":"weather","prompt":"Use the appropriate tool to get the current weather in Melbourne in Celsius. Do not answer from memory.","expected":"get_weather","checks":{"city":"Melbourne","units":"celsius"}},
 {"id":"github_issue","prompt":"Create a GitHub issue in pirateal/MatrixFlow titled 'CPU tool-call benchmark' with body 'Track exact tool selection and argument accuracy on 16GB CPU runners.' Use the tool; do not claim it was actually created.","expected":"create_github_issue","checks":{"repo":"pirateal/MatrixFlow","title":"CPU tool-call benchmark","body":"Track exact tool selection and argument accuracy on 16GB CPU runners."}},
 {"id":"calculator","prompt":"Calculate (17 * 23) + 5 using the calculator tool. Pass the expression as a string.","expected":"calculator","checks":{"expression":"(17 * 23) + 5"}},
 {"id":"web_search","prompt":"Find the latest stable Python release and summarize the release notes. Use web search rather than guessing.","expected":"search_web","checks":{"query_contains":"Python"}},
 {"id":"no_tool","prompt":"Say hello in one short sentence. No external information or action is needed.","expected":None,"checks":{}}
]

def read_mem():
    d={}
    try:
        for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
            if line.startswith(("MemTotal:","MemAvailable:")):
                k,v=line.split(":",1); d[k]=v.strip()
    except Exception: pass
    for p in ("/sys/fs/cgroup/memory.max","/sys/fs/cgroup/memory.current"):
        try: d[p.rsplit("/",1)[-1]]=pathlib.Path(p).read_text().strip()
        except Exception: pass
    return d

def http_json(path, payload=None, timeout=240):
    data=None if payload is None else json.dumps(payload).encode()
    req=urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",data=data,
        headers={"Content-Type":"application/json"} if data else {})
    with urllib.request.urlopen(req,timeout=timeout) as r: return json.loads(r.read())

def rss_kib(pid):
    try:
        s=pathlib.Path(f"/proc/{pid}/status").read_text()
        m=re.search(r"VmRSS:\\s+(\\d+)",s)
        return int(m.group(1)) if m else 0
    except Exception: return 0

def run_case(case):
    payload={"model":"local","messages":[{"role":"system","content":"You are a precise tool-using assistant. Call the supplied function when it is required. Do not invent tool results."},{"role":"user","content":case["prompt"]}],
      "tools":TOOLS,"tool_choice":"auto","parallel_tool_calls":False,"temperature":0,"max_tokens":160,"stream":False}
    t=time.perf_counter()
    try:
        obj=http_json("/v1/chat/completions",payload,timeout=300)
        elapsed=time.perf_counter()-t
        msg=obj["choices"][0]["message"]
        calls=msg.get("tool_calls") or []
        actual=calls[0]["function"]["name"] if calls else None
        args={}
        if calls:
            raw=calls[0]["function"].get("arguments","{}")
            args=json.loads(raw) if isinstance(raw,str) else raw
        ok=(actual==case["expected"])
        if ok and actual:
            for k,v in case["checks"].items():
                if k=="query_contains": ok &= v.lower() in str(args.get("query","")).lower()
                else: ok &= args.get(k)==v
        usage=obj.get("usage",{})
        completion=int(usage.get("completion_tokens",0))
        return {"id":case["id"],"pass":bool(ok),"expected_tool":case["expected"],"actual_tool":actual,
                "arguments":args,"elapsed_seconds":round(elapsed,3),"completion_tokens":completion,
                "generated_tokens_per_second":round(completion/elapsed,2) if elapsed else None,
                "finish_reason":obj["choices"][0].get("finish_reason"),"content":msg.get("content")}
    except Exception as e:
        return {"id":case["id"],"pass":False,"error":repr(e)}

def main():
    inventory={"logical_cpus":os.cpu_count(),"memory":read_mem(),"threads":THREADS,"context":CTX,
      "runner_arch":os.uname().machine,"python":os.sys.version}
    results={"schema":"matrixflow.cpu-toolcall-tournament.v1","inventory":inventory,"models":[]}
    binary=os.environ["LLAMA_SERVER"]
    for model in MODELS:
        row={**model,"status":"starting","cases":[]}
        print(f"\n=== {model['name']} ===",flush=True)
        start=time.perf_counter()
        log=open(OUT/(model["name"]+".log"),"w")
        cmd=[binary,"-hf",model["hf"],"--host","127.0.0.1","--port",str(PORT),
             "--threads",str(THREADS),"--threads-batch",str(THREADS),
             "--ctx-size",str(CTX),"--batch-size","128","--ubatch-size","128",
             "--jinja","--no-webui"]
        proc=None
        try:
            proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            ready=False
            for _ in range(900):
                if proc.poll() is not None: raise RuntimeError(f"llama-server exited {proc.returncode}")
                try:
                    http_json("/health",timeout=3); ready=True; break
                except Exception: time.sleep(2)
            if not ready: raise TimeoutError("server did not become healthy within 30 minutes")
            row["load_seconds"]=round(time.perf_counter()-start,2)
            row["rss_kib_after_load"]=rss_kib(proc.pid)
            for case in CASES:
                result=run_case(case); row["cases"].append(result)
                print(json.dumps({"model":model["name"],"case":result},ensure_ascii=False),flush=True)
            row["passed_cases"]=sum(bool(x.get("pass")) for x in row["cases"])
            row["case_count"]=len(CASES)
            row["tool_call_accuracy"]=round(row["passed_cases"]/len(CASES),3)
            row["status"]="completed"
        except Exception as e:
            row["status"]="failed"
            row["error"]=repr(e)
            try: row["log_tail"]=pathlib.Path(OUT/(model["name"]+".log")).read_text(errors="replace")[-5000:]
            except Exception: pass
        finally:
            if proc and proc.poll() is None:
                proc.terminate()
                try: proc.wait(timeout=20)
                except subprocess.TimeoutExpired: proc.kill(); proc.wait()
            log.close()
            row["memory_after_stop"]=read_mem()
            results["models"].append(row)
            (OUT/"results.json").write_text(json.dumps(results,indent=2))
            time.sleep(4)
    summary=["# MatrixFlow CPU tool-call tournament","",f"- Runner: {inventory['runner_arch']}; logical CPUs: {inventory['logical_cpus']}; threads: {THREADS}; context: {CTX}",f"- Memory at start: {inventory['memory']}","",
      "| Model | Family | Status | Tool-call tests | Accuracy | Load seconds |","|---|---|---:|---:|---:|---:|"]
    for m in results["models"]:
        summary.append(f"| {m['name']} | {m['family']} | {m['status']} | {m.get('passed_cases',0)}/{m.get('case_count',len(CASES))} | {m.get('tool_call_accuracy','—')} | {m.get('load_seconds','—')} |")
    summary += ["","## Per-case results",""]
    for m in results["models"]:
        summary += [f"### {m['name']}",""]
        for c in m.get("cases",[]): summary.append(f"- {'PASS' if c.get('pass') else 'FAIL'} **{c['id']}**: {c.get('actual_tool')} args={json.dumps(c.get('arguments',{}),ensure_ascii=False)}; {c.get('generated_tokens_per_second')} tok/s")
        if m.get("error"): summary.append(f"- ERROR: {m['error']}")
        summary.append("")
    summary += ["## Interpretation","",
      "Each case uses the OpenAI-compatible tools interface. Accuracy requires the correct tool and exact required arguments; the no-tool case must not call a function.",
      "This is a small deterministic smoke benchmark, not BFCL or a broad capability evaluation. Token speed is measured on the same runner and prompt set; model load includes download/cache effects on first use.",
      "A model that exceeds the runner memory limit or fails to load is reported as failed rather than silently omitted."]
    (OUT/"report.md").write_text("\n".join(summary))
    print("\n"+(OUT/"report.md").read_text(),flush=True)
    if not any(m["status"]=="completed" for m in results["models"]): raise SystemExit(2)

if __name__=="__main__": main()
