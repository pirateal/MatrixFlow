#!/usr/bin/env python3
"""Streaming specialist agent for one independent CPU Ollama runner."""
from __future__ import annotations
import json, os, time, urllib.request

DEFAULT_TASK = (
    "Improve the MatrixFlow Project Assistant for fast interactive technical work. "
    "Propose a CPU-only architecture for a streaming terminal and eight specialist agents "
    "running on separate GitHub Actions runners. Explain task routing, coordinator synthesis, "
    "worker communication, failure handling, and measurable performance tests. "
    "Keep recommendations specific, concise, and implementable."
)

def main():
    model=os.environ["SWARM_MODEL"]
    role=os.environ["SWARM_ROLE"]
    task=os.environ.get("SWARM_TASK","").strip() or DEFAULT_TASK
    system=("You are one specialist in an eight-agent MatrixFlow engineering swarm. Your role is "+role+
            ". Focus on your specialty. Return a concise, actionable review with 3-5 concrete "
            "recommendations, risks, and tests. Avoid generic advice and do not claim execution.")
    body={"model":model,"messages":[{"role":"system","content":system},{"role":"user","content":task}],
          "stream":True,"keep_alive":"15m",
          "options":{"temperature":0.15,"num_ctx":4096,"num_predict":450}}
    req=urllib.request.Request("http://127.0.0.1:11434/api/chat",data=json.dumps(body).encode(),
        headers={"Content-Type":"application/json"},method="POST")
    started=time.monotonic(); first=None; chunks=[]; final={}
    with urllib.request.urlopen(req,timeout=480) as response:
        for raw in response:
            if not raw.strip(): continue
            event=json.loads(raw.decode("utf-8"))
            part=event.get("message",{}).get("content","")
            if part:
                if first is None: first=time.monotonic()
                chunks.append(part)
                print(part,end="",flush=True)
            if event.get("done"):
                final=event
                break
    answer="".join(chunks)
    if not answer.strip(): raise RuntimeError("empty streamed model response")
    elapsed_ms=round((time.monotonic()-started)*1000)
    eval_count=final.get("eval_count")
    eval_duration=final.get("eval_duration")
    rate=(eval_count/(eval_duration/1_000_000_000)
          if isinstance(eval_count,(int,float)) and isinstance(eval_duration,(int,float)) and eval_duration>0
          else None)
    result={"agent_id":os.environ["SWARM_AGENT_ID"],"role":role,"model":model,"answer":answer,
            "elapsed_ms":elapsed_ms,"time_to_first_token_ms":round((first-started)*1000) if first else None,
            "prompt_eval_count":final.get("prompt_eval_count"),"eval_count":eval_count,
            "eval_duration_ns":eval_duration,"tokens_per_second":round(rate,2) if rate else None,
            "done_reason":final.get("done_reason")}
    with open("swarm-result.json","w",encoding="utf-8") as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
    print("\nSWARM_WORKER_PASS",json.dumps({k:v for k,v in result.items() if k!="answer"}))

if __name__=="__main__": main()
