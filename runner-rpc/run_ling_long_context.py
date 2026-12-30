#!/usr/bin/env python3
"""Long-context + native tool-call benchmark for Ling-3.0-tiny MoE."""
import json, os, pathlib, subprocess, time, urllib.request, re

OUT=pathlib.Path("matrixflow-longctx-results"); OUT.mkdir(exist_ok=True)
BIN=os.environ["LLAMA_SERVER"]; PORT=8080; THREADS=min(4,os.cpu_count() or 4)
MODEL="inclusionAI/Ling-3.0-tiny-GGUF:Q4_K_M"
TARGETS=[8192,32768,65536,120000]
TOOL={"type":"function","function":{"name":"lookup_ticket","description":"Look up a support ticket using its exact reference code.","parameters":{"type":"object","properties":{"ticket_code":{"type":"string"}},"required":["ticket_code"],"additionalProperties":False}}}
NONCE="MF-LONGCTX-7Q4K-29PX"
FILLER=("MatrixFlow distributed compute notes: cache-local execution, authenticated worker routing, durable task queues, "
        "controller leases, standby takeover, generation fencing, bidirectional transport, and reproducible CPU benchmarks. ")

def call(path,payload=None,timeout=600):
    data=None if payload is None else json.dumps(payload).encode()
    req=urllib.request.Request(f"http://127.0.0.1:{PORT}{path}",data=data,headers={"Content-Type":"application/json"} if data is not None else {})
    with urllib.request.urlopen(req,timeout=timeout) as r:return json.loads(r.read())
def token_count(s):
    x=call("/tokenize",{"content":s},timeout=600)
    return len(x.get("tokens",[]))
def rss(pid):
    try:
        m=re.search(r"VmRSS:\\s+(\\d+)",pathlib.Path(f"/proc/{pid}/status").read_text())
        return int(m.group(1)) if m else 0
    except:return 0
def make_prompt(target):
    head=("You are testing long-context retrieval. A support ticket in the following archive has an exact reference code. "
          f"The ticket reference is {NONCE}. The ticket is about a worker reconnecting after controller failover. "
          "Use lookup_ticket with the exact ticket_code from the archive. Do not invent or alter it.\n\nARCHIVE START\n")
    tail="\nARCHIVE END\nFind the exact ticket reference and call lookup_ticket. Return only the tool call."
    text=head
    # Grow in bounded increments, measuring actual model tokens.
    while True:
        candidate=text + FILLER*256 + tail
        n=token_count(candidate)
        if n >= target-1000: break
        text += FILLER*256
    # Trim by smaller blocks to stay close to target without exceeding it.
    while token_count(text+FILLER*8+tail) < target-250:
        text += FILLER*8
    prompt=text+tail
    n=token_count(prompt)
    if n >= 130000: raise RuntimeError(f"prompt too large: {n}")
    return prompt,n
def main():
    report={"runner":{"arch":os.uname().machine,"cpus":os.cpu_count(),"threads":THREADS,
                      "meminfo":pathlib.Path("/proc/meminfo").read_text().splitlines()[0]},
            "model":MODEL,"targets":TARGETS,"cases":[]}
    log=open(OUT/"llama-server.log","w"); proc=None
    cmd=[BIN,"-hf",MODEL,"--host","127.0.0.1","--port",str(PORT),"--threads",str(THREADS),
         "--threads-batch",str(THREADS),"--ctx-size","131072","--batch-size","512",
         "--ubatch-size","128","--jinja","--no-webui"]
    try:
        proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        for _ in range(1200):
            if proc.poll() is not None: raise RuntimeError(f"llama-server exited {proc.returncode}")
            try:call("/health",timeout=3);break
            except Exception:time.sleep(2)
        else:raise TimeoutError("server did not become healthy")
        report["load_seconds"]=round(time.perf_counter(),2)
        report["rss_after_load_kib"]=rss(proc.pid)
        for target in TARGETS:
            row={"target_tokens":target}
            try:
                prompt,n=make_prompt(target); row["prompt_tokens"]=n
                payload={"model":"local","messages":[{"role":"system","content":"You are an accurate assistant. Use the provided function when asked."},
                          {"role":"user","content":prompt}],
                         "tools":[TOOL],"tool_choice":"auto","temperature":0,"max_tokens":128,"stream":False}
                t=time.perf_counter(); obj=call("/v1/chat/completions",payload,timeout=1800); elapsed=time.perf_counter()-t
                msg=obj["choices"][0]["message"]; calls=msg.get("tool_calls") or []
                name=calls[0]["function"]["name"] if calls else None
                args=json.loads(calls[0]["function"].get("arguments","{}")) if calls else {}
                usage=obj.get("usage",{}); out=int(usage.get("completion_tokens",0))
                row.update({"pass":name=="lookup_ticket" and args.get("ticket_code")==NONCE,
                            "tool":name,"arguments":args,"elapsed_seconds":round(elapsed,2),
                            "completion_tokens":out,"output_tok_s":round(out/elapsed,2) if elapsed else 0,
                            "prompt_tok_s":round(n/elapsed,2) if elapsed else 0,
                            "finish_reason":obj["choices"][0].get("finish_reason"),
                            "rss_kib":rss(proc.pid)})
            except Exception as e: row.update({"pass":False,"error":repr(e),"rss_kib":rss(proc.pid)})
            report["cases"].append(row); (OUT/"results.json").write_text(json.dumps(report,indent=2))
            print(json.dumps(row),flush=True)
    except Exception as e:
        report["fatal_error"]=repr(e); report["log_tail"]=pathlib.Path(OUT/"llama-server.log").read_text(errors="replace")[-8000:]
    finally:
        if proc and proc.poll() is None: proc.terminate(); proc.wait(timeout=30)
        log.close()
        (OUT/"results.json").write_text(json.dumps(report,indent=2))
    lines=["# Ling-3.0-tiny MoE long-context tool-call benchmark","",
           f"Runner: {report['runner']}",f"Model: {MODEL}","",
           "| Target context | Actual prompt tokens | Tool call | Pass | End-to-end s | Output tok/s | RSS KiB |",
           "|---:|---:|---|---:|---:|---:|---:|"]
    for c in report["cases"]:
        lines.append(f"| {c['target_tokens']} | {c.get('prompt_tokens','—')} | {c.get('tool','—')} | {c.get('pass',False)} | {c.get('elapsed_seconds','—')} | {c.get('output_tok_s','—')} | {c.get('rss_kib','—')} |")
    lines += ["","This is a real llama.cpp CPU-only test on a GitHub-hosted Ubuntu runner. Each context level uses a unique exact-recall nonce embedded near the start of a synthetic archive, then requires a native OpenAI-compatible function call. Output tok/s includes the entire request latency; prompt tok/s is reported separately. This is a focused retrieval/tool-call stress test, not a general long-context quality evaluation."]
    (OUT/"report.md").write_text("\n".join(lines)); print("\n"+(OUT/"report.md").read_text(),flush=True)
if __name__=="__main__": main()
