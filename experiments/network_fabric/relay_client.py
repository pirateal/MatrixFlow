#!/usr/bin/env python3
"""Cross-runner payload echo and latency/throughput benchmark."""
import hashlib, json, os, statistics, time, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timezone
from pathlib import Path

REPO="pirateal/MatrixFlow"
ISSUE=526
RUN_ID=os.environ["GITHUB_RUN_ID"]
TOKEN=os.environ["GITHUB_TOKEN"]
OIDC_AUDIENCE="matrixflow-mhrf-dataplane"

def get_oidc_token():
    request_url=os.environ["ACTIONS_ID_TOKEN_REQUEST_URL"]
    request_token=os.environ["ACTIONS_ID_TOKEN_REQUEST_TOKEN"]
    separator="&" if "?" in request_url else "?"
    url=request_url+separator+urllib.parse.urlencode({"audience":OIDC_AUDIENCE})
    req=urllib.request.Request(url,headers={"Authorization":"Bearer "+request_token,"Accept":"application/json"})
    with urllib.request.urlopen(req,timeout=20) as response:
        return json.loads(response.read())["value"]

def api(url):
    req=urllib.request.Request(url,headers={"Accept":"application/vnd.github+json","Authorization":"Bearer "+TOKEN,"User-Agent":"MatrixFlow-DataPlane-Probe"})
    with urllib.request.urlopen(req,timeout=20) as response: return json.loads(response.read())

def find_endpoint():
    url="https://api.github.com/repos/"+REPO+"/issues/"+str(ISSUE)+"/comments?per_page=100&sort=updated&direction=desc"
    deadline=time.monotonic()+210
    while time.monotonic()<deadline:
        for comment in api(url):
            body=comment.get("body","")
            marker="<!-- MHRF_TUNNEL run="+RUN_ID+" -->"
            if marker not in body: continue
            try: state=json.loads(body.split("-->",1)[1].strip())
            except Exception: continue
            if state.get("status")=="online" and state.get("endpoint"): return state["endpoint"]
        time.sleep(5)
    raise TimeoutError("No active data-plane endpoint for run "+RUN_ID)

def make_payload(size,seed):
    chunks=[]; counter=0; total=0
    while total<size:
        block=hashlib.sha256(seed+counter.to_bytes(8,"big")).digest()
        chunks.append(block); total+=len(block); counter+=1
    return b"".join(chunks)[:size]

def percentile(values,p):
    ordered=sorted(values)
    return ordered[min(len(ordered)-1,int(round((len(ordered)-1)*p)))]

def main():
    endpoint=find_endpoint()
    parsed=urllib.parse.urlsplit(endpoint)
    oidc_token=get_oidc_token()
    opener=urllib.request.build_opener()
    results=[]
    for size in (1024,65536,262144,1048576):
        samples=[]
        for repeat in range(3):
            data=make_payload(size,(RUN_ID+str(size)+str(repeat)).encode())
            digest=hashlib.sha256(data).hexdigest()
            last_error=None
            retry_wait=0.0
            retry_count=0
            elapsed=None
            for attempt in range(8):
                request=urllib.request.Request(endpoint.rstrip("/")+"/echo",data=data,method="POST",headers={"Authorization":"Bearer "+oidc_token,"Content-Type":"application/octet-stream","X-MatrixFlow-SHA256":digest})
                attempt_started=time.perf_counter()
                try:
                    with opener.open(request,timeout=60) as response:
                        echoed=response.read()
                        returned_digest=response.headers.get("X-MatrixFlow-SHA256")
                    elapsed=time.perf_counter()-attempt_started
                    last_error=None
                    break
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    last_error=exc
                    retry_count+=1
                    delay=min(2+attempt*2,12)
                    retry_wait+=delay
                    time.sleep(delay)
            if last_error is not None:
                raise RuntimeError("Tunnel connection failed after DNS/route retries: "+str(last_error))
            actual=hashlib.sha256(echoed).hexdigest()
            if echoed!=data or actual!=digest or returned_digest!=digest:
                raise RuntimeError("Echo integrity failure for payload size "+str(size))
            samples.append({"seconds":elapsed,"mib_per_second":(size/(1024*1024))/max(elapsed,1e-9),"startup_retries":retry_count,"retry_wait_seconds":retry_wait,"sha256":digest})
        latencies=[x["seconds"] for x in samples]
        rates=[x["mib_per_second"] for x in samples]
        results.append({"payload_bytes":size,"repetitions":len(samples),"integrity":"passed","latency_seconds_median":statistics.median(latencies),"latency_seconds_p95":percentile(latencies,.95),"throughput_mib_s_median":statistics.median(rates),"samples":samples})
    report={"run_id":RUN_ID,"client_arch":os.getenv("RUNNER_ARCH"),"client_os":os.getenv("RUNNER_OS"),"endpoint_host":parsed.hostname,"transport":"HTTPS over Cloudflare Quick Tunnel; centrally relayed, not direct peer TCP","measured_utc":datetime.now(timezone.utc).isoformat(),"results":results}
    out=Path("network-fabric-output"); out.mkdir(exist_ok=True)
    (out/"tunnel-benchmark.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__=="__main__": main()
