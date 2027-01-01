#!/usr/bin/env python3
"""MatrixFlow LFM2 four-host inference benchmarks.

Modes:
  local: one complete Q4_K_M model on this host (baseline or replica).
  distributed: one Q4_K_M model sharded over four remote llama.cpp RPC devices.
  opencode: local Q4_K_M inference plus an OpenCode file-tool integration test.
"""
from __future__ import annotations
import argparse, hashlib, json, os, pathlib, subprocess, time, traceback
import urllib.request, urllib.error
from datetime import datetime, timezone

REPO = "LiquidAI/LFM2-24B-A2B-GGUF"
FILES = {
    "local": ("LFM2-24B-A2B-Q4_K_M.gguf", 14_000_000_000),
    "distributed": ("LFM2-24B-A2B-Q4_K_M.gguf", 14_000_000_000),
}

def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()

def download_model(repo: str, filename: str, minimum: int, target: pathlib.Path,
                   log: pathlib.Path, timeout: int) -> dict:
    url = f"https://huggingface.co/{repo}/resolve/main/{filename}?download=true"
    started = time.monotonic()
    cmd = ["curl", "-fL", "--continue-at", "-", "--retry", "8",
           "--retry-all-errors", "--retry-delay", "3", url, "-o", str(target)]
    with log.open("w") as out:
        p = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)
        while p.poll() is None:
            if time.monotonic() - started > timeout:
                p.terminate()
                try: p.wait(timeout=10)
                except subprocess.TimeoutExpired: p.kill(); p.wait()
                raise TimeoutError(f"Download timed out: {filename}")
            time.sleep(10)
            size = target.stat().st_size if target.exists() else 0
            print(f"MODEL_PROGRESS file={filename} bytes={size} GiB={size/1024**3:.2f}", flush=True)
        rc = p.wait()
    size = target.stat().st_size if target.exists() else 0
    if rc or size < minimum:
        raise RuntimeError(f"Model download incomplete rc={rc} bytes={size} required={minimum}; see {log}")
    return {"url": url, "bytes": size, "GiB": round(size/1024**3, 3),
            "download_seconds": round(time.monotonic()-started, 2), "sha256": sha256(target)}

def post_json(url: str, payload: dict, timeout: int) -> tuple[dict, float]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type":"application/json"}, method="POST")
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r: body = r.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:3000]}") from e
    return json.loads(body), time.perf_counter()-start

def wait_health(base: str, proc: subprocess.Popen, log: pathlib.Path, timeout: int):
    deadline = time.monotonic()+timeout
    while time.monotonic()<deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited rc={proc.returncode}; see {log}")
        try:
            with urllib.request.urlopen(base+"/health", timeout=5) as r:
                if r.status == 200: return
        except Exception: pass
        time.sleep(5)
    raise TimeoutError(f"llama-server health timeout; see {log}")

def run_generation(base: str, tokens: int, timeout: int) -> dict:
    payload = {
        "model":"lfm2-24b-a2b",
        "messages":[
            {"role":"system","content":"You are a concise technical assistant. Follow the user's instruction exactly."},
            {"role":"user","content":"Explain how a distributed computer cluster shares work. Write a detailed answer of approximately 120 words. Do not stop after one sentence."}
        ],
        "temperature":0, "max_tokens":tokens, "stream":False
    }
    response, elapsed = post_json(base+"/v1/chat/completions", payload, timeout)
    usage = response.get("usage") or {}
    timing = response.get("timings") or {}
    prompt = int(usage.get("prompt_tokens") or 0)
    generated = int(usage.get("completion_tokens") or 0)
    decode = timing.get("predicted_per_second")
    prefill = timing.get("prompt_per_second")
    if generated <= 0:
        raise RuntimeError(f"No completion tokens returned: {response}")
    return {
        "wall_seconds":round(elapsed,4), "prompt_tokens":prompt, "completion_tokens":generated,
        "prompt_tokens_per_second":float(prefill) if prefill is not None else round(prompt/elapsed,3),
        "decode_tokens_per_second":float(decode) if decode is not None else None,
        "effective_completion_tokens_per_second":round(generated/elapsed,3) if elapsed else None,
        "server_timings":timing, "finish_reason":(response.get("choices") or [{}])[0].get("finish_reason"),
        "text":((response.get("choices") or [{}])[0].get("message") or {}).get("content","")
    }


def run_opencode(base: str, out: pathlib.Path, timeout: int, context: int) -> dict:
    """Exercise OpenCode's OpenAI-compatible provider and a real file tool."""
    project = out / "opencode-project"
    project.mkdir(parents=True, exist_ok=True)
    config = {
        "$schema": "https://opencode.ai/config.json",
        "model": "matrixflow/lfm2",
        "providers": {
            "matrixflow": {
                "name": "MatrixFlow llama.cpp",
                "package": "@opencode/ai/providers/openai-compatible",
                "settings": {"baseURL": base + "/v1", "apiKey": "matrixflow-local"},
                "models": {
                    "lfm2": {
                        "name": "LFM2-24B-A2B Q4_K_M",
                        "capabilities": {"tool_call": True},
                        "limit": {"context": context, "output": 128},
                    }
                },
            }
        },
    }
    (project / "opencode.json").write_text(json.dumps(config, indent=2) + "\n")
    install_log = out / "opencode-install.log"
    with install_log.open("w") as log:
        install = subprocess.run(
            ["npm", "install", "--global", "@opencode/cli"],
            stdout=log, stderr=subprocess.STDOUT, timeout=timeout, check=False,
        )
    if install.returncode:
        raise RuntimeError(f"OpenCode CLI installation failed; see {install_log}")
    prompt = (
        "Use your file-writing tool to create opencode-proof.txt in the current "
        "project with exactly this one line: MATRIXFLOW_LFM2_OPENCODE_TOOL_PASS. "
        "Then read the file with your file-reading tool and confirm its exact contents. "
        "Do not just print the line; actually create and read the file."
    )
    command = [
        "opencode", "run", "--model", "matrixflow/lfm2",
        "--auto", "--format", "json", prompt,
    ]
    started = time.monotonic()
    proc = subprocess.run(
        command, cwd=project, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, timeout=timeout, check=False,
    )
    elapsed = time.monotonic() - started
    (out / "opencode-run.log").write_text(proc.stdout)
    proof = project / "opencode-proof.txt"
    actual = proof.read_text().strip() if proof.exists() else None
    expected = "MATRIXFLOW_LFM2_OPENCODE_TOOL_PASS."
    if proc.returncode or actual != expected:
        raise RuntimeError(
            f"OpenCode tool smoke test failed rc={proc.returncode}; "
            f"proof={actual!r}; see {out / 'opencode-run.log'}"
        )
    version = subprocess.run(
        ["opencode", "--version"], text=True, capture_output=True,
        timeout=30, check=False,
    ).stdout.strip()
    return {
        "status": "PASS", "elapsed_seconds": round(elapsed, 3),
        "cli_version": version, "provider": "matrixflow/lfm2",
        "tool_test": "write file then read it back", "proof": actual,
    }

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--mode",choices=["baseline","replica","distributed","opencode"],required=True)
    ap.add_argument("--node",type=int,required=True)
    ap.add_argument("--llama-server",required=True)
    ap.add_argument("--model-dir",default="model-cache")
    ap.add_argument("--output-dir",default="lfm2-results")
    ap.add_argument("--threads",type=int,default=4)
    ap.add_argument("--tokens",type=int,default=128)
    ap.add_argument("--context",type=int,default=1024)
    ap.add_argument("--rpc",default="")
    ap.add_argument("--timeout",type=int,default=3600)
    a=ap.parse_args()
    out=pathlib.Path(a.output_dir); cache=pathlib.Path(a.model_dir)
    out.mkdir(parents=True,exist_ok=True); cache.mkdir(parents=True,exist_ok=True)
    status={"timestamp_utc":datetime.now(timezone.utc).isoformat(),"mode":a.mode,
            "node":a.node,"model_repo":REPO,"architecture":"LFM2-24B-A2B MoE",
            "active_parameters_estimate":"2B per token","threads":a.threads,
            "requested_generation_tokens":a.tokens,"context":a.context,"status":"FAIL"}
    server=None; logstream=None
    try:
        if a.mode=="distributed":
            filename,minimum=FILES["distributed"]
            if not a.rpc or len(a.rpc.split(","))!=4: raise ValueError("distributed mode requires four RPC endpoints")
        else:
            filename,minimum=FILES["local"]
        model=cache/filename
        if not model.exists() or model.stat().st_size<minimum:
            status["download"]=download_model(REPO,filename,minimum,model,out/"model-download.log",a.timeout)
        status["model_file"]=filename
        status["model_bytes"]=model.stat().st_size
        status["model_sha256"]=sha256(model)
        cmd=[a.llama_server,"--model",str(model),"--ctx-size",str(a.context),
             "--threads",str(a.threads),"--host","127.0.0.1","--port","8080","--jinja"]
        if a.mode=="distributed":
            # Layer splitting keeps each layer's weights on one remote worker.
            # This reduces cross-runner activation traffic compared with row splitting.
            cmd += ["--n-gpu-layers","99","--rpc",a.rpc,
                    "--split-mode","layer","--tensor-split","1,1,1,1","-lv","5"]
            cmd[cmd.index("--threads")+1]="1"
        status["server_command"]=cmd
        env=os.environ.copy()
        env["OMP_NUM_THREADS"]="1" if a.mode=="distributed" else str(a.threads)
        env["OPENBLAS_NUM_THREADS"]="1"
        env["GGML_RPC_DEBUG"]="2"
        log=out/"llama-server.log"; logstream=log.open("w")
        start=time.monotonic()
        server=subprocess.Popen(cmd,env=env,stdout=logstream,stderr=subprocess.STDOUT)
        wait_health("http://127.0.0.1:8080",server,log,a.timeout)
        status["model_load_seconds"]=round(time.monotonic()-start,2)
        status["generation"]=run_generation("http://127.0.0.1:8080",a.tokens,a.timeout)
        if a.mode=="opencode":
            status["opencode"]=run_opencode(
                "http://127.0.0.1:8080", out, a.timeout, a.context
            )
        status["status"]="PASS"
        if a.mode=="distributed":
            status["rpc_split_mode"]="layer"
            status["interpretation"]="One Q4_K_M LFM2-24B-A2B model was loaded through four remote CPU RPC devices using layer-split placement to reduce inter-node activation traffic."
        elif a.mode=="baseline":
            status["interpretation"]="One complete Q4_K_M LFM2-24B-A2B model ran on one CPU host."
        elif a.mode=="opencode":
            status["interpretation"]="OpenCode connected to the local llama.cpp OpenAI-compatible endpoint and completed a real file-write/read tool cycle."
        else:
            status["interpretation"]="One complete Q4_K_M model ran independently on this replica; compare all four node artifacts for aggregate throughput."
    except Exception as e:
        status["error"]=str(e); status["traceback"]=traceback.format_exc()
    finally:
        if server and server.poll() is None:
            server.terminate()
            try: server.wait(timeout=20)
            except subprocess.TimeoutExpired: server.kill(); server.wait()
        if logstream: logstream.close()
    (out/"status.json").write_text(json.dumps(status,indent=2)+"\n")
    print(json.dumps(status,indent=2),flush=True)
    if status["status"]!="PASS": raise SystemExit(1)

if __name__=="__main__": main()
