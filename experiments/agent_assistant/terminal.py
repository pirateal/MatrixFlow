#!/usr/bin/env python3
"""Interactive streaming terminal for a local Ollama MatrixFlow agent.
Agent conversation only; this program never executes OS shell commands.
"""
import argparse, json, os, re, sys, time, urllib.request, urllib.error

SYSTEM = ("You are a MatrixFlow technical agent. Help with engineering, code review, "
         "debugging and research. Be concise, state assumptions, and never claim to have "
         "run tests or accessed files unless you actually did so.")

def ask(url, model, history, timeout):
    body = {"model": model, "messages": [{"role":"system","content":SYSTEM}] + history[-24:],
            "stream": True, "keep_alive": "15m",
            "options": {"temperature":0.2,"num_ctx":4096,"num_predict":1200}}
    req = urllib.request.Request(url.rstrip("/")+"/api/chat", data=json.dumps(body).encode(),
          headers={"Content-Type":"application/json"}, method="POST")
    started=time.monotonic(); first=None; chunks=[]
    with urllib.request.urlopen(req, timeout=timeout) as response:
        for raw in response:
            if not raw.strip(): continue
            event=json.loads(raw.decode("utf-8"))
            part=event.get("message",{}).get("content","")
            if part:
                if first is None: first=time.monotonic()
                chunks.append(part); print(part,end="",flush=True)
            if event.get("done"):
                tokens=event.get("eval_count")
                duration=event.get("eval_duration")
                rate=(tokens/(duration/1_000_000_000)
                      if isinstance(tokens,(int,float)) and isinstance(duration,(int,float)) and duration>0
                      else None)
                return "".join(chunks), {
                    "elapsed_ms":round((time.monotonic()-started)*1000),
                    "ttft_ms":round((first-started)*1000) if first else None,
                    "tokens":tokens, "eval_duration_ns":duration,
                    "tokens_per_second":round(rate,2) if rate else None}
    raise RuntimeError("Ollama stream ended without a final response")

def main():
    p=argparse.ArgumentParser(description="MatrixFlow streaming agent terminal")
    p.add_argument("--url",default=os.environ.get("MATRIXFLOW_OLLAMA_URL",os.environ.get("OLLAMA_HOST","http://127.0.0.1:11434")))
    p.add_argument("--model",default=os.environ.get("MATRIXFLOW_MODEL","deepseek-coder:1.3b"))
    p.add_argument("--timeout",type=int,default=300); a=p.parse_args()
    if "://" not in a.url:
        a.url="http://"+a.url
    try:
        req=urllib.request.Request(a.url.rstrip("/")+"/api/tags")
        with urllib.request.urlopen(req,timeout=5) as response:
            if response.status != 200: raise RuntimeError("unexpected HTTP status "+str(response.status))
    except Exception as exc:
        print("Cannot reach Ollama at %s: %s" % (a.url,str(exc)),file=sys.stderr)
        return 2
    history=[]
    print("MatrixFlow Agent Terminal |",a.model)
    print("Commands: /model TAG, /clear, /help, /quit")
    print("Agent conversation only; no OS shell execution.\n")
    while True:
        try: line=input("you> ").strip()
        except (EOFError,KeyboardInterrupt): print("\nSession closed."); return 0
        if not line: continue
        if line=="/quit": return 0
        if line=="/help": print("/model TAG changes model; /clear resets context; /quit exits."); continue
        if line=="/clear": history.clear(); print("Context cleared."); continue
        if line.startswith("/model "):
            selected=line[7:].strip()
            if not re.fullmatch(r"[A-Za-z0-9._:-]+",selected):
                print("Invalid Ollama model tag."); continue
            a.model=selected; history.clear(); print("Model:",a.model,"(context reset)."); continue
        history.append({"role":"user","content":line})
        print("agent> ",end="",flush=True)
        try:
            answer,stats=ask(a.url,a.model,history,a.timeout); history.append({"role":"assistant","content":answer})
            print("\n\n[%.2fs | first token %s ms | %s tokens | %s tok/s]\n" %
                  (stats["elapsed_ms"]/1000,stats["ttft_ms"],stats["tokens"],stats["tokens_per_second"]))
        except Exception as e:
            history.pop(); print("\nERROR:",str(e))
    return 0

if __name__=="__main__": raise SystemExit(main())
