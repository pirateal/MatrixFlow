#!/usr/bin/env python3
"""GitHub Actions artifact-mediated, simultaneous two-runner exchange."""
import argparse, hashlib, json, os, pathlib, time, urllib.request

def sha(data):
    return hashlib.sha256(data).hexdigest()

def api_artifact_exists(name, timeout):
    token=os.environ["GITHUB_TOKEN"]; repo=os.environ["GITHUB_REPOSITORY"]; run=os.environ["GITHUB_RUN_ID"]
    url=f"https://api.github.com/repos/{repo}/actions/runs/{run}/artifacts?per_page=100"
    deadline=time.monotonic()+timeout
    while time.monotonic()<deadline:
        req=urllib.request.Request(url,headers={"Authorization":f"Bearer {token}","Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"})
        with urllib.request.urlopen(req,timeout=20) as r: payload=json.load(r)
        if any(x.get("name")==name and not x.get("expired") for x in payload.get("artifacts",[])):
            print(f"ARTIFACT_AVAILABLE name={name}"); return
        time.sleep(2)
    raise TimeoutError(f"Timed out waiting for artifact {name}")

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest="cmd",required=True)
    q=sub.add_parser("prepare"); q.add_argument("--role",choices=["a","b"],required=True); q.add_argument("--size-mib",type=int,default=4); q.add_argument("--out",default="out")
    q=sub.add_parser("wait"); q.add_argument("--name",required=True); q.add_argument("--timeout",type=int,default=240)
    q=sub.add_parser("respond"); q.add_argument("--role",choices=["a","b"],required=True); q.add_argument("--peer-dir",default="peer"); q.add_argument("--out",default="response")
    q=sub.add_parser("verify-response"); q.add_argument("--role",choices=["a","b"],required=True); q.add_argument("--peer-dir",default="peer-response"); q.add_argument("--own-dir",default="out")
    a=p.parse_args()
    if a.cmd=="wait": api_artifact_exists(a.name,a.timeout); return
    if a.cmd=="prepare":
        if not 1<=a.size_mib<=64: raise SystemExit("size-mib must be 1..64")
        d=pathlib.Path(a.out); d.mkdir(parents=True,exist_ok=True); size=a.size_mib*1024*1024
        data=bytes(((i*31+(17 if a.role=="a" else 93))&255) for i in range(size))
        (d/"payload.bin").write_bytes(data)
        (d/"manifest.json").write_text(json.dumps({"protocol":"MF-GITHUB-ARTIFACT-FDX-v1","role":a.role,"bytes":size,"sha256":sha(data)},indent=2))
        print(f"PUBLISHED role={a.role} bytes={size} sha256={sha(data)}")
    elif a.cmd=="respond":
        peer="b" if a.role=="a" else "a"; d=pathlib.Path(a.peer_dir); m=json.loads((d/"manifest.json").read_text()); data=(d/"payload.bin").read_bytes()
        if sha(data)!=m["sha256"] or m["role"]!=peer: raise SystemExit("Peer payload integrity/identity failure")
        transformed=bytes(x^0xA5 for x in data[::-1]); out=pathlib.Path(a.out); out.mkdir(parents=True,exist_ok=True)
        (out/"response.bin").write_bytes(transformed)
        (out/"manifest.json").write_text(json.dumps({"protocol":"MF-GITHUB-ARTIFACT-FDX-v1","role":a.role,"responding_to":peer,"input_sha256":sha(data),"bytes":len(transformed),"sha256":sha(transformed)},indent=2))
        print(f"RESPONSE_READY role={a.role} received_from={peer} bytes={len(data)}")
    else:
        peer="b" if a.role=="a" else "a"; d=pathlib.Path(a.peer_dir); m=json.loads((d/"manifest.json").read_text()); data=(d/"response.bin").read_bytes()
        own=json.loads((pathlib.Path(a.own_dir)/"manifest.json").read_text()); own_data=(pathlib.Path(a.own_dir)/"payload.bin").read_bytes()
        expected=bytes(x^0xA5 for x in own_data[::-1])
        if m["role"]!=peer or m["responding_to"]!=a.role: raise SystemExit("Response peer identity mismatch")
        if m["input_sha256"]!=own["sha256"] or len(data)!=m["bytes"] or sha(data)!=m["sha256"] or data!=expected:
            raise SystemExit("Response transform, length or checksum mismatch")
        print(f"BIDIRECTIONAL_RESPONSE_VERIFIED receiver={a.role} sender={peer} bytes={len(data)} sha256={sha(data)}")

if __name__=="__main__": main()
