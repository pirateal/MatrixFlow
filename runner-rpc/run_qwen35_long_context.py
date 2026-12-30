#!/usr/bin/env python3
"""Qwen3.5-4B 256K long-context native function-call benchmark."""
import json, os, pathlib, subprocess, time, urllib.request, re
OUT=pathlib.Path("matrixflow-qwen35-results"); OUT.mkdir(exist_ok=True)
BIN=os.environ["LLAMA_SERVER"]; PORT=8080; THREADS=min(4,os.cpu_count() or 4)
MODEL="SoAIHQ/Qwen3.5-4B-GGUF:Q4_K_M"
TARGETS=[8192,65536,131072,240000]
TOOL={"type":"function","function":{"name":"lookup_ticket","description":"Look up a support ticket using its exact reference code.","parameters":{"type":"object","properties":{"ticket_code":{"type":"string"}},"required":["ticket_code"],"additionalProperties":False}}}
NONCE="MF-QWEN35-256K-4B-8X2P"
FILLER=("MatrixFlow distributed compute archive: CPU cache locality, worker registration, authenticated routes, durable queues, "
        "controller lease renewal, standby takeover, generation fencing, transport retries, and benchmark reproducibility. ")
def call(path,payload=None,timeout=900):
    data=None if payload is None else json.dumps(payload).encode()
    req=urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",data=data,headers={"Content-Type":"application/json"} if data is not None else {})
    with urllib.request.urlopen(req,timeout=timeout) as r:return json.loads(r.read())
def count(s):return len(call("/tokenize",{"content":s})["tokens"])
def rss(pid):
    try:
        m=re.search(r"VmRSS:\\s+(\\d+)",pathlib.Path(f"/proc/{pid}/status").read_text())
        return int(m.group(1)) if m else 0
    except:return 0
def build_prompt(target):
    head=("Long-context retrieval test. The exact ticket reference is "+NONCE+". The ticket concerns an ARM worker reconnecting "
          "after a controller lease expires. Search the complete archive and call lookup_ticket with the exact reference.\nARCHIVE START\n")
    tail="\nARCHIVE END\nCall lookup_ticket with the exact ticket reference from the archive."
    text=head
    while count(text+FILLER*256+tail)<target-1200:text+=FILLER*256
    while count(text+FILLER*8+tail)<target-250:text+=FILLER*8
    prompt=text+tail; n=count(prompt)
    if n>250000:raise RuntimeError(f"prompt too large: {n}")
    return prompt,n
def main():
    report={"runner":{"arch":os.uname().machine,"cpus":os.cpu_count(),"threads":THREADS,
                      "meminfo":pathlib.Path("/proc/meminfo").read_text().splitlines()[0]},
            "model":MODEL,"context_limit":262144,"cases":[]}
    log=open(OUT/"llama-server.log","w"); proc=None; start=time.perf_counter()
    cmd=[BIN,"-hf",MODEL,"--host","127.0.0.1","--port",str(PORT),"--threads",str(THREADS),
         "--threads-batch",str(THREADS),"--ctx-size","262144","--batch-size","512","--ubatch-size","128","--jinja","--no-webui"]
    try:
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        for _ in range(1200):
            if proc.poll() is not None:raise RuntimeError(f"llama-server exited {proc.returncode}")
            try:call("/health",timeout=3);break
            except Exception:time.sleep(2)
        else:raise TimeoutError("server did not become healthy")
        report["load_seconds"]=round(time.perf_counter()-start,2);report["rss_after_load_kib"]=rss(proc.pid)
        for target in TARGETS:
            row={"target_tokens":target}
            try:
                prompt,n=build_prompt(target);row["prompt_tokens"]=n
                p={"model":"local","messages":[{"role":"system","content":"You are an accurate assistant. Use the function when asked."},
                    {"role":"user","content":prompt}],"tools":[TOOL],"tool_choice":"auto","temperature":0,
                    "max_tokens":128,"stream":False,"chat_template_kwargs":{"enable_thinking":False}}
                t=time.perf_counter();obj=call("/v1/chat/completions",p,timeout=2400);elapsed=time.perf_counter()-t
                msg=obj["choices"][0]["message"];calls=msg.get("tool_calls") or []
                name=calls[0]["function"]["name"] if calls else None
                args=json.loads(calls[0]["function"].get("arguments","{}")) if calls else {}
                out=int(obj.get("usage",{}).get("completion_tokens",0))
                row.update({"pass":name=="lookup_ticket" and args.get("ticket_code")==NONCE,"tool":name,"arguments":args,
                    "elapsed_seconds":round(elapsed,2),"completion_tokens":out,"output_tok_s":round(out/elapsed,2) if elapsed else 0,
                    "prompt_tok_s":round(n/elapsed,2) if elapsed else 0,"finish_reason":obj["choices"][0].get("finish_reason"),
                    "rss_kib":rss(proc.pid)})
            except Exception as e:row.update({"pass":False,"error":repr(e),"rss_kib":rss(proc.pid)})
            report["cases"].append(row);(OUT/"results.json").write_text(json.dumps(report,indent=2));print(json.dumps(row),flush=True)
    except Exception as e:
        report["fatal_error"]=repr(e);report["log_tail"]=pathlib.Path(OUT/"llama-server.log").read_text(errors="replace")[-8000:]
    finally:
        if proc and proc.poll() is None:proc.terminate();proc.wait(timeout=30)
        log.close();(OUT/"results.json").write_text(json.dumps(report,indent=2))
    lines=["# Qwen3.5-4B 256K long-context tool-call benchmark","",f"Runner: {report['runner']}",f"Model: {MODEL}",f"Load seconds: {report.get('load_seconds','—')}","",
      "| Target | Prompt tokens | Tool | Pass | Request seconds | Output tok/s | Prompt tok/s | RSS KiB |",
      "|---:|---:|---|---:|---:|---:|---:|---:|"]
    for c in report["cases"]:lines.append(f"| {c['target_tokens']} | {c.get('prompt_tokens','—')} | {c.get('tool','—')} | {c.get('pass',False)} | {c.get('elapsed_seconds','—')} | {c.get('output_tok_s','—')} | {c.get('prompt_tok_s','—')} | {c.get('rss_kib','—')} |")
    lines+=["","Each request embeds a unique nonce in the archive and requires an exact native OpenAI-compatible function call. CPU-only, four threads, 262144 context, thinking disabled. Throughput includes full prompt processing plus generation latency; prompt tok/s is input tokens divided by end-to-end request time. Synthetic retrieval stress test, not broad long-context quality validation."]
    (OUT/"report.md").write_text("\n".join(lines));print("\n"+(OUT/"report.md").read_text(),flush=True)
if __name__=="__main__":main()
