#!/usr/bin/env python3
"""Run one independent specialist on a CPU Ollama worker."""
import json, os, time, urllib.request

def main():
    model=os.environ["SWARM_MODEL"]; role=os.environ["SWARM_ROLE"]
    task=os.environ.get("SWARM_TASK","Design a practical CPU agent swarm for MatrixFlow.")
    system=("You are one specialist in an eight-agent engineering swarm. Your role is "+role+
            ". Work independently. Give concrete recommendations, assumptions, risks and tests. "
            "Do not claim execution.")
    body={"model":model,"messages":[{"role":"system","content":system},{"role":"user","content":task}],
          "stream":False,"keep_alive":"15m",
          "options":{"temperature":0.2,"num_ctx":4096,"num_predict":900}}
    req=urllib.request.Request("http://127.0.0.1:11434/api/chat",data=json.dumps(body).encode(),
        headers={"Content-Type":"application/json"},method="POST")
    start=time.monotonic()
    with urllib.request.urlopen(req,timeout=480) as response:
        data=json.loads(response.read(2*1024*1024).decode())
    answer=data.get("message",{}).get("content","")
    if not answer.strip(): raise RuntimeError("empty model response")
    result={"agent_id":os.environ["SWARM_AGENT_ID"],"role":role,"model":model,"answer":answer,
            "elapsed_ms":round((time.monotonic()-start)*1000),
            "prompt_eval_count":data.get("prompt_eval_count"),"eval_count":data.get("eval_count"),
            "eval_rate":data.get("eval_rate"),"done_reason":data.get("done_reason")}
    with open("swarm-result.json","w",encoding="utf-8") as f: json.dump(result,f,ensure_ascii=False,indent=2)
    print("SWARM_WORKER_PASS",json.dumps({k:v for k,v in result.items() if k!="answer"}))

if __name__=="__main__": main()
