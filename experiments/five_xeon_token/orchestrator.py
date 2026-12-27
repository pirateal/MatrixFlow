#!/usr/bin/env python3
"""Five-node best-available CPU acquisition and distributed Qwen2.5-32B benchmark."""
from __future__ import annotations
import argparse, csv, hashlib, json, os, pathlib, platform, random, re, shutil, socket, subprocess, time, urllib.error, urllib.request
from datetime import datetime, timezone

MIB=1024**2
GIB=1024**3
TARGET=2
MODEL_REPO="bartowski/Qwen2.5-32B-Instruct-GGUF"
MODEL_REVISION="main"
MODEL_FILE="Qwen2.5-32B-Instruct-Q4_K_M.gguf"
MODEL_MIN_BYTES=18_000_000_000
HIT_PREFIX="mf-five-token-candidate-"
AUTH_PREFIX="mf-five-token-auth-"
CONNECTED_PREFIX="mf-five-token-connected-"
PROOF_PREFIX="mf-five-token-proof-"

def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00","Z")

def read(path):
    try: return pathlib.Path(path).read_text().strip()
    except OSError: return None

def size_bytes(raw):
    if not raw: return None
    try:
        unit=raw[-1].upper()
        return int(raw[:-1])*{"K":1024,"M":MIB,"G":GIB}[unit] if unit in "KMG" else int(raw)
    except (ValueError,KeyError): return None

def l3_inventory():
    groups={}
    for d in pathlib.Path("/sys/devices/system/cpu").glob("cpu[0-9]*/cache/index*"):
        if read(d/"level")!="3": continue
        item={"type":read(d/"type"),"id":read(d/"id"),"shared_cpu_list":read(d/"shared_cpu_list"),
              "size_raw":read(d/"size"),"size_bytes":size_bytes(read(d/"size"))}
        groups.setdefault((item["type"],item["id"],item["shared_cpu_list"],item["size_bytes"]),item)
    rows=list(groups.values())
    return rows,sum(int(x["size_bytes"] or 0) for x in rows)

def memory_info():
    vals={}
    try:
        for line in pathlib.Path("/proc/meminfo").read_text().splitlines():
            k,v=line.split(":",1); p=v.strip().split()
            if p and p[0].isdigit(): vals[k]=int(p[0])*1024
    except OSError: pass
    limit=None
    for p in ("/sys/fs/cgroup/memory.max","/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        raw=read(p)
        if raw and raw.isdigit() and int(raw)<(1<<60):
            limit=int(raw) if limit is None else min(limit,int(raw))
    total=vals.get("MemTotal",0)
    return vals, min(total,limit) if limit else total, limit

def gh_context():
    base=os.getenv("GH_API_URL",os.getenv("GITHUB_API_URL","https://api.github.com")).rstrip("/")
    repo=os.getenv("GH_REPOSITORY",os.getenv("GITHUB_REPOSITORY",""))
    run=os.getenv("GH_RUN_ID",os.getenv("GITHUB_RUN_ID",""))
    token=os.getenv("GH_TOKEN",os.getenv("GITHUB_TOKEN",""))
    if not all((base,repo,run,token)): raise RuntimeError("Missing GitHub Actions API context/token")
    return base,repo,run,token

def gh_get(path):
    base,repo,run,token=gh_context()
    url=f"{base}/repos/{repo}/actions/runs/{run}/{path.lstrip('/')}"
    for attempt in range(6):
        req=urllib.request.Request(url,headers={"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28","User-Agent":"MatrixFlow-Five-Xeon"})
        try:
            with urllib.request.urlopen(req,timeout=30) as r: return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (403,429,500,502,503,504) and attempt<5:
                wait=int(e.headers.get("Retry-After","0") or 0) or min(30,2**(attempt+1))
                print(f"GITHUB_API_RETRY={e.code} WAIT={wait}s",flush=True); time.sleep(wait); continue
            raise
        except (urllib.error.URLError,TimeoutError):
            if attempt==5: raise
            time.sleep(min(30,2**(attempt+1)))
    raise RuntimeError("GitHub API retry exhausted")

def artifacts():
    out=[]; page=1
    while True:
        data=gh_get(f"artifacts?per_page=100&page={page}")
        batch=data.get("artifacts",[])
        out.extend(x for x in batch if not x.get("expired",False))
        if len(batch)<100: return out
        page+=1

def jobs():
    out=[]; page=1
    while True:
        data=gh_get(f"jobs?per_page=100&page={page}")
        batch=data.get("jobs",[]); out.extend(batch)
        if len(batch)<100: return out
        page+=1

def gh_download(name,dest):
    _,repo,run,_=gh_context()
    p=pathlib.Path(dest)
    if p.exists(): shutil.rmtree(p)
    p.mkdir(parents=True,exist_ok=True)
    r=subprocess.run(["gh","run","download",run,"--repo",repo,"--name",name,"--dir",str(p)],capture_output=True,text=True,timeout=180)
    if r.returncode: raise RuntimeError(f"artifact {name}: {r.stderr[-800:]}")

def output(k,v):
    f=os.getenv("GITHUB_OUTPUT")
    if f:
        with open(f,"a") as s: s.write(f"{k}={v}\n")

def cpu_microbenchmark():
    """Run a short native integer-mixing benchmark; return operations/second."""
    src = r'''
#include <stdint.h>
#include <stdio.h>
#include <time.h>
int main(void) {
    volatile uint64_t x = 0x9e3779b97f4a7c15ULL;
    uint64_t n = 0;
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    double elapsed = 0.0;
    do {
        for (uint64_t i = 0; i < 1000000ULL; ++i) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        }
        n += 1000000ULL;
        clock_gettime(CLOCK_MONOTONIC, &b);
        elapsed = (double)(b.tv_sec-a.tv_sec) + (double)(b.tv_nsec-a.tv_nsec)/1e9;
    } while (elapsed < 1.0);
    printf("%.0f\n", (double)n / elapsed);
    return x == 0;
}
'''
    root=pathlib.Path("/tmp/mf-cpu-probe"); root.mkdir(exist_ok=True)
    c=root/"probe.c"; exe=root/"probe"
    c.write_text(src)
    build=subprocess.run(["gcc","-O3","-o",str(exe),str(c)],capture_output=True,text=True,timeout=15)
    if build.returncode: return 0.0, "compile_failed: "+build.stderr[-300:]
    run=subprocess.run([str(exe)],capture_output=True,text=True,timeout=8)
    if run.returncode: return 0.0, "run_failed: "+run.stderr[-300:]
    try: return float(run.stdout.strip()), "native_64bit_integer_mix_1s"
    except ValueError: return 0.0, "invalid_benchmark_output"

def probe(a):
    cpu=subprocess.run(["lscpu"],capture_output=True,text=True,timeout=15).stdout
    model=next((x.split(":",1)[1].strip() for x in cpu.splitlines() if x.lower().startswith("model name:")),"unknown")
    arch=platform.machine().lower()
    l3,total_l3=l3_inventory()
    mem,usable,limit=memory_info()
    disk=shutil.disk_usage("/")
    logical=os.cpu_count() or 0
    bench,bench_method=cpu_microbenchmark()
    checks={
      "x86_64_architecture":arch in ("x86_64","amd64"),
      "at_least_four_logical_cpus":logical>=4,
      "at_least_8_gib_usable_ram":usable>=8*GIB,
      "at_least_10_gib_free_disk":disk.free>=10*GIB,
    }
    report={
      "schema":"matrixflow.best-available-cpu-candidate.v1","worker_id":a.worker_id,
      "runner_name":os.getenv("RUNNER_NAME"),"runner_os":os.getenv("RUNNER_OS"),"runner_arch":os.getenv("RUNNER_ARCH"),
      "cpu_model":model,"logical_cpus":logical,"memory_total_bytes":mem.get("MemTotal"),
      "memory_usable_bytes":usable,"memory_available_bytes":mem.get("MemAvailable"),
      "cgroup_memory_limit_bytes":limit,"root_disk_free_bytes":disk.free,
      "l3_groups":l3,"unique_visible_l3_bytes":total_l3,"unique_visible_l3_mib":round(total_l3/MIB,2),
      "cpu_benchmark_ops_per_second":bench,"cpu_benchmark_method":bench_method,
      "checks":checks,"qualified":all(checks.values()),"probe_utc":utc(),
      "interpretation":"Guest-visible VM inventory plus a one-second native integer benchmark; not proof of exclusive physical host or cache isolation."
    }
    pathlib.Path(a.output).write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2)); print("BEST_AVAILABLE_CPU_QUALIFIED="+str(report["qualified"]).lower(),flush=True)
    output("qualified",str(report["qualified"]).lower())
    return 0

def gate(a):
    reports=[x for x in artifacts() if x.get("name","").startswith(HIT_PREFIX)]
    proceed=len(reports)<a.target
    print(f"CPU_CANDIDATE_REPORTS={len(reports)}/{a.target}",flush=True)
    output("continue",str(proceed).lower())
    return 0

def select(a):
    deadline=time.monotonic()+a.timeout
    while time.monotonic()<deadline:
        reports=[x for x in artifacts() if x.get("name","").startswith(HIT_PREFIX)]
        elapsed=a.timeout-max(0,deadline-time.monotonic())
        print(f"CPU_ACQUISITION elapsed={int(elapsed)}s reports={len(reports)} target={a.target}",flush=True)
        if len(reports)>=a.target:
            print(f"CPU_ACQUISITION_COMPLETE reports={len(reports)}; selecting immediately",flush=True)
            break
        time.sleep(min(5,max(1,deadline-time.monotonic())))
    js={j["name"]:j for j in jobs()}
    candidates=[]; seen=set()
    reports=[x for x in artifacts() if x.get("name","").startswith(HIT_PREFIX)]
    for h in reports:
        wid=h["name"][len(HIT_PREFIX):]
        job=next((j for name,j in js.items() if name.startswith(f"Candidate {wid} (")),None)
        if not job or job.get("runner_id") is None or job["runner_id"] in seen: continue
        tmp=pathlib.Path(a.temp)/("candidate-"+wid)
        try:
            gh_download(h["name"],tmp)
            files=list(tmp.glob("*.json"))
            if not files: continue
            hw=json.loads(files[0].read_text())
        except Exception as e:
            print(f"CANDIDATE_REPORT_ERROR worker={wid} error={e}",flush=True); continue
        if not hw.get("qualified"): continue
        seen.add(job["runner_id"])
        candidates.append({"worker_id":wid,"runner_id":job["runner_id"],"runner_name":job.get("runner_name"),
                           "job_id":job["id"],"hardware":hw})
    candidates.sort(key=lambda w:(float(w["hardware"].get("cpu_benchmark_ops_per_second",0)),
                                  int(w["hardware"].get("logical_cpus",0)),
                                  int(w["hardware"].get("memory_usable_bytes",0)),
                                  int(w["hardware"].get("unique_visible_l3_bytes",0))),reverse=True)
    selected=candidates[:a.target]
    for i,w in enumerate(selected,1): w["remote_port"]=51000+i
    result={"schema":"matrixflow.best-available-cpu-selection.v1",
            "status":"PASS" if len(selected)>=1 else "INSUFFICIENT",
            "target_count":a.target,"acquired_count":len(selected),
            "single_worker_fallback":len(selected)==1,
            "acquisition_window_seconds":a.timeout,"candidate_reports":len(reports),
            "selected_workers":selected,"created_utc":utc()}
    p=pathlib.Path(a.output); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2),flush=True)
    if len(selected)<1:
        raise TimeoutError(f"No usable CPU workers acquired within {a.timeout}s")
    print(f"BEST_AVAILABLE_CPU_WORKERS_SELECTED={len(selected)} target={a.target} fallback={len(selected)==1}",flush=True)
    return 0

def worker_select(a):
    sel=json.loads(pathlib.Path(a.selection).read_text())
    w=next((x for x in sel.get("selected_workers",[]) if x["worker_id"]==a.worker_id),None)
    ok=sel.get("status")=="PASS" and w is not None
    output("selected",str(ok).lower())
    if w: output("remote_port",str(w["remote_port"]))
    print(f"WORKER_SELECTED={str(ok).lower()} worker={a.worker_id}")
    return 0

def prepare_auth(a):
    sel=json.loads(pathlib.Path(a.selection).read_text())
    entries={}
    root=pathlib.Path(a.temp); root.mkdir(parents=True,exist_ok=True)
    for w in sel["selected_workers"]:
        wid=w["worker_id"]; dest=root/("auth-"+wid); gh_download(AUTH_PREFIX+wid,dest)
        enc=dest/"password.enc"; user=dest/"username.txt"
        if not enc.is_file() or not user.is_file(): raise RuntimeError(f"Missing auth for {wid}")
        password_file=root/("pw-"+wid)
        r=subprocess.run(["openssl","pkeyutl","-decrypt","-inkey",a.private_key,"-in",str(enc),"-out",str(password_file),"-pkeyopt","rsa_padding_mode:oaep","-pkeyopt","rsa_oaep_md:sha256"],capture_output=True,text=True)
        if r.returncode: raise RuntimeError(f"Unable to decrypt {wid}: {r.stderr}")
        entries[user.read_text().strip()+":"+password_file.read_text().strip()]=[""]
    p=pathlib.Path(a.output); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(entries)); os.chmod(p,0o600)
    print(f"CHISEL_AUTH_ENTRIES={len(entries)}")
    return 0

def wait_artifact_names(names,timeout):
    deadline=time.monotonic()+timeout; wanted=set(names); last=set()
    while time.monotonic()<deadline:
        have={x.get("name") for x in artifacts()}
        ready=wanted & have
        if ready!=last:
            print(f"ARTIFACT_HANDOFF={len(ready)}/{len(wanted)}",flush=True); last=ready
        if wanted<=have: return
        time.sleep(10)
    raise TimeoutError(f"Timed out waiting for artifacts: {sorted(wanted-last)}")

def sha256(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""): h.update(block)
    return h.hexdigest()

def download_model(path,timeout,model_repo,model_revision,model_file,min_bytes):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and path.stat().st_size>=min_bytes:
        return {"status":"CACHE_HIT","bytes":path.stat().st_size,"seconds":0}
    url=f"https://huggingface.co/{model_repo}/resolve/{model_revision}/{model_file}?download=true"
    log_path=path.parent/"model-download.log"
    cmd=["curl","-fL","--continue-at","-","--retry","8","--retry-all-errors","--retry-delay","3",url,"-o",str(path)]
    start=time.monotonic(); last=path.stat().st_size if path.exists() else 0; sample=start
    with open(log_path,"w") as log:
        p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
        while p.poll() is None:
            time.sleep(15); now=time.monotonic(); size=path.stat().st_size if path.exists() else 0
            print(f"MODEL_DOWNLOAD_PROGRESS bytes={size} gib={size/GIB:.2f} rate_mib_s={max(0,size-last)/(max(0.01,now-sample))/MIB:.2f}",flush=True)
            last,size0,sample=size,size,now
            if now-start>timeout:
                p.terminate()
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:p.kill();p.wait()
                break
    rc=p.wait(); elapsed=time.monotonic()-start; size=path.stat().st_size if path.exists() else 0
    result={"return_code":rc,"bytes":size,"gib":round(size/GIB,3),"seconds":round(elapsed,2),"log_file":str(log_path)}
    print("MODEL_DOWNLOAD_FINISHED "+json.dumps(result),flush=True)
    if rc or size<min_bytes: raise RuntimeError("Model download incomplete: "+json.dumps(result))
    return result

def benchmark(a):
    out=pathlib.Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    status={"schema":"matrixflow.best-available-cpu-token-benchmark.v1","status":"FAIL","timestamp_utc":utc(),
            "model_repo":MODEL_REPO,"model_revision":MODEL_REVISION,"model_file":MODEL_FILE,
            "worker_count":TARGET,"worker_threads_per_node":4,"distributed_worker_threads":8,
            "coordinator_client_threads":1,"requested_tokens":a.tokens,"context_size":a.context}
    try:
        sel=json.loads(pathlib.Path(a.selection).read_text())
        workers=sel.get("selected_workers",[])
        if sel.get("status")!="PASS" or len(workers)<1: raise RuntimeError("No qualified CPU worker selected")
        endpoints=[f"127.0.0.1:{w['remote_port']}" for w in workers]
        worker_count=len(workers)
        status["worker_count"]=worker_count
        status["single_worker_fallback"]=worker_count==1
        status["selected_workers"]=sel["selected_workers"];status["rpc_endpoints"]=endpoints
        missing=set(endpoints);deadline=time.monotonic()+a.endpoint_timeout
        while missing and time.monotonic()<deadline:
            for ep in tuple(missing):
                host,port=ep.rsplit(":",1)
                try:
                    with socket.create_connection((host,int(port)),timeout=3):missing.remove(ep)
                except OSError:pass
            if missing:time.sleep(2)
        if missing:raise TimeoutError("RPC endpoints unavailable: "+",".join(sorted(missing)))
        status["rpc_endpoints_ready"]=True
        if worker_count==1:
            model_repo="bartowski/Qwen2.5-7B-Instruct-GGUF"
            model_revision="main"
            model_file="Qwen2.5-7B-Instruct-Q4_K_M.gguf"
            model_min_bytes=4_000_000_000
            model_dir=pathlib.Path(a.model_dir)/"single-worker"
        else:
            model_repo,model_revision,model_file=MODEL_REPO,MODEL_REVISION,MODEL_FILE
            model_min_bytes=MODEL_MIN_BYTES
            model_dir=pathlib.Path(a.model_dir)/"two-worker"
        status.update({"model_repo":model_repo,"model_revision":model_revision,"model_file":model_file})
        model=model_dir/model_file
        status["model_download"]=download_model(model,a.download_timeout,model_repo,model_revision,model_file,model_min_bytes)
        status["model_bytes"]=model.stat().st_size
        status["model_gib"]=round(model.stat().st_size/GIB,3)
        status["model_sha256"]=sha256(model)
        cli=pathlib.Path(a.llama_cli)
        if not cli.is_file():raise FileNotFoundError(cli)
        prompt=("Explain how MatrixFlow can benchmark CPU inference and report token throughput. "
                "Describe the compute workload, memory use, and network synchronization.")
        cmd=[str(cli),"-m",str(model),"-p",prompt,"-n",str(a.tokens),"-c",str(a.context),
             "--temp","0","--no-display-prompt","-t","1","-ngl","99","--rpc",",".join(endpoints),
             "--tensor-split",",".join(["1"]*worker_count),"-lv","5"]
        env=dict(os.environ);env.update({"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1","GGML_RPC_DEBUG":"2"})
        log=out/"five-xeon-qwen32-inference.log";start=time.monotonic()
        with open(log,"w") as f:
            p=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=env)
            while p.poll() is None:
                time.sleep(15);elapsed=time.monotonic()-start
                print(f"INFERENCE_RUNNING elapsed_seconds={int(elapsed)}",flush=True)
                if elapsed>a.inference_timeout:
                    p.terminate()
                    try:p.wait(timeout=15)
                    except subprocess.TimeoutExpired:p.kill();p.wait()
                    break
        rc=p.wait();elapsed=time.monotonic()-start;text=log.read_text(errors="replace")
        pm=re.search(r"prompt eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*(?:tokens|runs)\s*\(\s*([0-9.]+)\s*ms per token,\s*([0-9.]+)\s*tokens per second",text,re.I)
        em=re.search(r"(?<!prompt )eval time\s*=\s*([0-9.]+)\s*ms\s*/\s*(\d+)\s*(?:tokens|runs)\s*\(\s*([0-9.]+)\s*ms per token,\s*([0-9.]+)\s*tokens per second",text,re.I)
        status.update({"return_code":rc,"inference_wall_seconds":round(elapsed,3),
            "prompt_eval_ms":float(pm.group(1)) if pm else None,
            "prompt_tokens_per_second":float(pm.group(4)) if pm else None,
            "decode_eval_ms":float(em.group(1)) if em else None,
            "generated_tokens":int(em.group(2)) if em else None,
            "decode_tokens_per_second":float(em.group(4)) if em else None,
            "model_loaded_evidence":bool(re.search(r"load_tensors|model loaded|model size",text,re.I)),
            "inference_log":str(log),"inference_log_bytes":log.stat().st_size})
        if rc:raise RuntimeError(f"llama-cli exited with code {rc}; inspect inference log")
        if not em or int(em.group(2))<1:raise RuntimeError("No generated-token timing line found")
        status["status"]="PASS"
        status["interpretation"]=f"{worker_count} highest-ranked available CPU RPC worker(s) executed one Qwen2.5-32B Q4 model; verify each worker GRAPH_COMPUTE proof."
    except Exception as e:status["error"]=str(e)
    finally:(out/"status.json").write_text(json.dumps(status,indent=2)+"\n")
    print(json.dumps(status,indent=2),flush=True)
    return 0 if status["status"]=="PASS" else 1

def make_proof(a):
    sel=json.loads(pathlib.Path(a.selection).read_text());status=json.loads(pathlib.Path(a.status).read_text())
    w=next((x for x in sel["selected_workers"] if x["worker_id"]==a.worker_id),{})
    text=pathlib.Path(a.log).read_text(errors="replace")
    count=sum("GRAPH_COMPUTE" in line.upper() for line in text.splitlines())
    hw=w.get("hardware",{})
    proof={"schema":"matrixflow.best-available-cpu-worker-proof.v1","worker_id":a.worker_id,"runner_id":w.get("runner_id"),
        "cpu_model":hw.get("cpu_model"),"logical_cpus":hw.get("logical_cpus"),
        "unique_visible_l3_mib":hw.get("unique_visible_l3_mib"),"coordinator_status":status.get("status"),
        "graph_compute_commands":count,"proof":"PASS" if status.get("status")=="PASS" and count>0 else "FAIL"}
    pathlib.Path(a.output).write_text(json.dumps(proof,indent=2)+"\n");print(json.dumps(proof,indent=2))
    return 0 if proof["proof"]=="PASS" else 1

def verify(a):
    status=json.loads(pathlib.Path(a.status).read_text())
    proofs=[json.loads(p.read_text()) for p in pathlib.Path(a.proofs).glob("worker-proof-*.json")]
    passed=[p for p in proofs if p.get("proof")=="PASS"]
    ids=[p.get("runner_id") for p in passed]
    report={"coordinator_status":status.get("status"),"generated_tokens":status.get("generated_tokens"),
        "prompt_tokens_per_second":status.get("prompt_tokens_per_second"),
        "decode_tokens_per_second":status.get("decode_tokens_per_second"),
        "worker_proofs":proofs,"passing_worker_proofs":len(passed),
        "distinct_runner_ids":len(set(ids)),"target_workers":status.get("worker_count",TARGET),
        "single_worker_fallback":status.get("single_worker_fallback",False)}
    print(json.dumps(report,indent=2))
    required=int(status.get("worker_count") or TARGET)
    ok=status.get("status")=="PASS" and len(passed)==required and len(set(ids))==required and int(status.get("generated_tokens") or 0)>0
    print(("SINGLE_WORKER" if required==1 else "TWO_NODE_DISTRIBUTED")+"_TOKEN_TEST="+("PASS" if ok else "FAIL"))
    pathlib.Path(a.output).write_text(json.dumps(report,indent=2)+"\n")
    return 0 if ok else 1

def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest="cmd",required=True)
    x=s.add_parser("probe");x.add_argument("--worker-id",required=True);x.add_argument("--output",required=True);x.set_defaults(fn=probe)
    x=s.add_parser("gate");x.add_argument("--target",type=int,default=TARGET);x.set_defaults(fn=gate)
    x=s.add_parser("select");x.add_argument("--target",type=int,default=TARGET);x.add_argument("--timeout",type=int,default=7200);x.add_argument("--temp",default="/tmp/mf-five-selection");x.add_argument("--output",required=True);x.set_defaults(fn=select)
    x=s.add_parser("worker-select");x.add_argument("--selection",required=True);x.add_argument("--worker-id",required=True);x.set_defaults(fn=worker_select)
    x=s.add_parser("prepare-auth");x.add_argument("--selection",required=True);x.add_argument("--private-key",required=True);x.add_argument("--temp",default="/tmp/mf-five-auth");x.add_argument("--output",required=True);x.set_defaults(fn=prepare_auth)
    x=s.add_parser("benchmark");x.add_argument("--selection",required=True);x.add_argument("--llama-cli",required=True);x.add_argument("--model-dir",default="model-cache");x.add_argument("--output-dir",default="coordinator-output");x.add_argument("--tokens",type=int,default=64);x.add_argument("--context",type=int,default=512);x.add_argument("--endpoint-timeout",type=int,default=600);x.add_argument("--download-timeout",type=int,default=5400);x.add_argument("--inference-timeout",type=int,default=7200);x.set_defaults(fn=benchmark)
    x=s.add_parser("proof");x.add_argument("--selection",required=True);x.add_argument("--status",required=True);x.add_argument("--worker-id",required=True);x.add_argument("--log",required=True);x.add_argument("--output",required=True);x.set_defaults(fn=make_proof)
    x=s.add_parser("verify");x.add_argument("--status",required=True);x.add_argument("--proofs",required=True);x.add_argument("--output",required=True);x.set_defaults(fn=verify)
    a=p.parse_args();return a.fn(a)
if __name__=="__main__":raise SystemExit(main())
