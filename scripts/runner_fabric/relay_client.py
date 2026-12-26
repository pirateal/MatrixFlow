#!/usr/bin/env python3
"""Four-node bidirectional relay test; all traffic uses outbound HTTPS/TCP."""
import argparse, json, os, time, urllib.request, urllib.error, base64

API = "https://api.github.com/repos/{repo}/contents/{path}"
PATH = "experiments/distributed_runners/relay-endpoint.json"

def request(url, token=None, data=None, method=None):
    headers = {"User-Agent":"MatrixFlow-runner-fabric","Accept":"application/vnd.github+json"}
    if token: headers["Authorization"] = "Bearer " + token
    if data is not None: headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=25) as r:
        return r.status, r.read()

def endpoint(repo, token, run_id):
    url = API.format(repo=repo, path=PATH) + "?ref=" + os.environ.get("GITHUB_REF_NAME", "distributed-runners/k3s-rotation")
    for _ in range(90):
        try:
            _, raw = request(url, token)
            obj = json.loads(raw)
            data = json.loads(base64.b64decode(obj["content"]))
            if str(data.get("run_id")) == str(run_id):
                return data["url"].rstrip("/")
        except Exception:
            pass
        time.sleep(2)
    raise TimeoutError("Timed out waiting for relay endpoint publication")

def call(url, payload=None, retries=7):
    """Retry transient Cloudflare/relay gateway failures without hiding client errors."""
    raw = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=raw, headers={"Content-Type":"application/json","User-Agent":"MatrixFlow-node"})
    delay = 0.25
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=25) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 204:
                return 204, exc.read()
            if exc.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == retries:
                raise
        time.sleep(delay)
        delay = min(delay * 2, 4.0)
    raise RuntimeError("relay request retry loop exhausted")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--node", required=True, type=int)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--run-id", required=True)
    args = ap.parse_args()
    token = os.environ["GH_TOKEN"]
    base = endpoint(args.repo, token, args.run_id)
    ready = False
    last_error = None
    for attempt in range(60):
        try:
            status, _ = call(base + "/health")
            if status == 200:
                ready = True
                break
        except Exception as exc:
            last_error = str(exc)
        time.sleep(2)
    if not ready:
        raise RuntimeError(f"Relay endpoint did not become reachable: {base}; last error: {last_error}")
    peers = [n for n in range(1,5) if n != args.node]
    start = time.perf_counter()
    for peer in peers:
        call(base + "/send", payload={"from":str(args.node),"to":str(peer),"payload":f"hello:{args.node}->{peer}"})
    received, latencies = set(), []
    deadline = time.time() + 150
    transient_errors = 0
    while len(received) < 3 and time.time() < deadline:
        try:
            status, raw = call(base + f"/recv/{args.node}")
            if status == 204:
                time.sleep(0.2)
                continue
            if status == 200:
                msg = json.loads(raw)
                received.add(msg["from"])
                latencies.append((time.time()-msg["sent_at"])*1000)
        except Exception as exc:
            transient_errors += 1
            print(f"temporary receive error ({transient_errors}): {exc}", flush=True)
            time.sleep(0.5)
    elapsed = time.perf_counter()-start
    print(json.dumps({"node":args.node,"relay":base,"peers_received":sorted(received),"messages":len(received),"elapsed_s":round(elapsed,3),"avg_delivery_ms":round(sum(latencies)/len(latencies),1) if latencies else None,"transient_errors":transient_errors},indent=2))
    if len(received) != 3: raise SystemExit(f"node {args.node} did not receive all peer messages: {received}")

if __name__ == "__main__": main()
