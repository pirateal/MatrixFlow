#!/usr/bin/env python3
"""Reproducible CPU-only local-vs-MatrixFlow-RPC model benchmark."""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, platform, re, subprocess, time

PROMPT = ("Explain how a four-computer CPU cluster can run a language model "
          "larger than the RAM of one computer. Give a concise technical answer.")

def run(cmd, timeout, log):
    start = time.monotonic()
    p = subprocess.run(cmd, text=True, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, timeout=timeout, check=False)
    elapsed = time.monotonic() - start
    pathlib.Path(log).write_text(p.stdout, encoding="utf-8")
    if p.returncode:
        raise RuntimeError(f"exit={p.returncode}; see {log}\n{p.stdout[-5000:]}")
    return p.stdout, elapsed

def rate(text, label):
    # Anchor to the exact line label: "eval time" must not match the earlier
    # "prompt eval time" line in llama.cpp's benchmark summary.
    patterns = [
        rf"^\s*{re.escape(label)}\s*=.*?\(\s*([0-9]+(?:\.[0-9]+)?)\s+tokens per second\s*\)",
        rf"^\s*{re.escape(label)}\s*=.*?([0-9]+(?:\.[0-9]+)?)\s*(?:tokens per second|t/s)",
    ]
    for pattern in patterns:
        m = re.search(pattern, text, re.I | re.M)
        if m:
            return float(m.group(1))
    return None

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(4*1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--cli",required=True); ap.add_argument("--model",required=True)
    ap.add_argument("--rpc",default=""); ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--tokens",type=int,default=96); ap.add_argument("--context",type=int,default=1024)
    ap.add_argument("--mode",choices=("compare","rpc-only"),default="compare")
    ap.add_argument("--output-dir",required=True)
    a=ap.parse_args()
    out=pathlib.Path(a.output_dir); out.mkdir(parents=True,exist_ok=True)
    model=pathlib.Path(a.model)
    if not model.is_file(): raise FileNotFoundError(model)
    if a.mode=="rpc-only" and not a.rpc: raise ValueError("rpc-only requires --rpc")
    cli=str(pathlib.Path(a.cli).resolve())
    dev,dev_s=run([cli,"--rpc",a.rpc,"--list-devices"],90,out/"devices.txt") if a.rpc else ("",0)
    common=[cli,"-m",str(model),"-t",str(a.threads),"-c",str(a.context),
            "-b","128","-ub","128","-n",str(a.tokens),"--temp","0",
            "--seed","42","--no-display-prompt","--simple-io","-p",PROMPT]
    report={"model":model.name,"model_bytes":model.stat().st_size,
            "model_sha256":sha256(model),"architecture":platform.machine(),
            "logical_cpus":os.cpu_count(),"threads":a.threads,"tokens_requested":a.tokens,
            "context":a.context,"rpc_endpoints":a.rpc.split(",") if a.rpc else [],
            "rpc_device_listing_seconds":round(dev_s,3),"devices_output":dev[-16000:],
            "mode":a.mode,"runs":{}}
    if a.mode=="compare":
        text,wall=run(common+["-ngl","0"],1800,out/"local.log")
        r=rate(text,"eval time")
        if r is None: raise RuntimeError("Could not parse local generation rate; inspect local.log")
        report["runs"]["local_cpu"]={"generation_tokens_per_second":r,"wall_seconds":round(wall,3)}
    if a.rpc:
        text,wall=run(common+["-ngl","99","--rpc",a.rpc],3600,out/"distributed.log")
        r=rate(text,"eval time"); pr=rate(text,"prompt eval time")
        if r is None: raise RuntimeError("Could not parse RPC generation rate; inspect distributed.log")
        report["runs"]["matrixflow_rpc_cpu"]={"generation_tokens_per_second":r,
            "prompt_tokens_per_second":pr,"wall_seconds":round(wall,3)}
    if "local_cpu" in report["runs"] and "matrixflow_rpc_cpu" in report["runs"]:
        l=report["runs"]["local_cpu"]["generation_tokens_per_second"]
        d=report["runs"]["matrixflow_rpc_cpu"]["generation_tokens_per_second"]
        report["distributed_over_local_decode_ratio"]=round(d/l,4)
    report["result"]="PASS"
    (out/"result.json").write_text(json.dumps(report,indent=2,sort_keys=True))
    print("MATRIXFLOW_TOKEN_SPEED_RESULT "+json.dumps(report,sort_keys=True),flush=True)

if __name__=="__main__": main()
