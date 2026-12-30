#!/usr/bin/env python3
"""Authenticated eight-runner hub-and-spoke UDP reachability/throughput probe.

GitHub issue comments carry only run-scoped rendezvous metadata. Payloads use
per-worker X25519/HKDF/AES-GCM keys and travel directly over UDP to one elected
high-cache runner. This is a diagnostic, not a persistent tunnel.
"""
from __future__ import annotations
import argparse, base64, hashlib, hmac, json, os, secrets, socket, struct, time, urllib.parse, urllib.request
from datetime import datetime
from pathlib import Path
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

API="https://api.github.com"
ISSUE=526
MARKER="<!-- MATRIXFLOW_HUB_SPOKE_V1 "
STUN=("74.125.250.129",19302)
MAGIC=0x2112A442
COOKIE=bytes.fromhex("2112a442")

def api(method,url,token,body=None):
    raw=None if body is None else json.dumps(body).encode()
    req=urllib.request.Request(url,data=raw,method=method,headers={
        "Authorization":f"Bearer {token}","Accept":"application/vnd.github+json",
        "X-GitHub-Api-Version":"2022-11-28","User-Agent":"MatrixFlow-Hub-Spoke-Probe",
        **({"Content-Type":"application/json"} if raw else {})})
    with urllib.request.urlopen(req,timeout=20) as r: return json.load(r)

def stun(sock):
    tx=secrets.token_bytes(12)
    req=struct.pack("!HHI",1,0,MAGIC)+tx
    sock.sendto(req,STUN); sock.settimeout(4)
    data,_=sock.recvfrom(2048)
    if len(data)<20 or data[:2]!=b"\x01\x01": raise RuntimeError("STUN binding response invalid")
    pos=20
    while pos+4<=len(data):
        attr,n=struct.unpack("!HH",data[pos:pos+4]); v=data[pos+4:pos+4+n]
        if attr==0x0020 and n>=8 and v[1]==1:
            port=struct.unpack("!H",v[2:4])[0]^(MAGIC>>16)
            ip=bytes(x^y for x,y in zip(v[4:8],COOKIE))
            return socket.inet_ntop(socket.AF_INET,ip),port
        pos+=4+((n+3)&~3)
    raise RuntimeError("STUN XOR-MAPPED-ADDRESS missing")

def derive(priv,pub,session,worker,hub):
    shared=priv.exchange(X25519PublicKey.from_public_bytes(base64.b64decode(pub)))
    salt=hashlib.sha256(f"MatrixFlow/{session}/{worker}/{hub}".encode()).digest()
    return HKDF(algorithm=hashes.SHA256(),length=32,salt=salt,info=b"MatrixFlow/hub-spoke/v1").derive(shared)

def comments(root,token,since):
    q=urllib.parse.urlencode({"per_page":100,"since":since})
    return api("GET",f"{root}/issues/{ISSUE}/comments?{q}",token)

def publish(root,token,run,worker,state,cid=None):
    body=MARKER+run+" "+worker+" -->\n"+json.dumps(state,sort_keys=True,separators=(",",":"))
    if cid is None: return api("POST",root+f"/issues/{ISSUE}/comments",token,{"body":body})["id"]
    api("PATCH",f"{root}/issues/comments/{cid}",token,{"body":body}); return cid

def parse(c,run):
    body=c.get("body","")
    if c.get("user",{}).get("login")!="github-actions[bot]" or MARKER not in body: return None
    try:
        head,raw=body.split("-->",1); meta=head.split(MARKER,1)[1].strip().split()
        val=json.loads(raw.strip())
        if meta[0]!=run or val.get("run")!=run or val.get("worker")!=meta[1]: return None
        return meta[1],val,c["id"]
    except Exception: return None

def enc(key,obj,aad):
    nonce=secrets.token_bytes(12)
    raw=json.dumps(obj,separators=(",",":"),sort_keys=True).encode()
    return nonce+AESGCM(key).encrypt(nonce,raw,aad)

def dec(key,raw,aad):
    return json.loads(AESGCM(key).decrypt(raw[:12],raw[12:],aad))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--worker-id",required=True); p.add_argument("--reports-dir",default="mesh-reports")
    p.add_argument("--duration",type=int,default=75); a=p.parse_args()
    reports=[json.loads(x.read_text()) for x in sorted(Path(a.reports_dir).glob("candidate-*.json"))]
    chosen=sorted({str(x["worker_id"]) for x in reports if x.get("acquisition_target",{}).get("qualified")})[:8]
    if len(chosen)!=8: raise RuntimeError(f"expected 8 selected worker reports, got {len(chosen)}")
    if a.worker_id not in chosen: print(f"HUB_SPOKE_NOT_SELECTED={a.worker_id}"); return
    hub=chosen[0]; is_hub=a.worker_id==hub
    token=os.environ.get("GITHUB_TOKEN") or os.environ["GH_TOKEN"]
    repo=os.environ["GITHUB_REPOSITORY"]; run=os.environ["GITHUB_RUN_ID"]; attempt=os.environ.get("GITHUB_RUN_ATTEMPT","1")
    session=f"{run}-{attempt}"; root=f"{API}/repos/{repo}"
    runmeta=api("GET",root+f"/actions/runs/{run}",token)
    if str(runmeta.get("id"))!=run or runmeta.get("head_sha")!=os.environ.get("GITHUB_SHA"):
        raise PermissionError("GitHub run identity validation failed")
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); sock.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,4*1024*1024)
    sock.bind(("0.0.0.0",0)); sock.settimeout(.2)
    endpoint=stun(sock)
    priv=X25519PrivateKey.generate()
    pub=base64.b64encode(priv.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)).decode()
    state={"run":session,"worker":a.worker_id,"pub":pub,"endpoint":{"ip":endpoint[0],"port":endpoint[1]} if is_hub else None}
    since=datetime.fromisoformat(runmeta["created_at"].replace("Z","+00:00")).isoformat(timespec="seconds").replace("+00:00","Z")
    own=None
    for c in comments(root,token,since):
        x=parse(c,session)
        if x and x[0]==a.worker_id: own=x[2]
    own=publish(root,token,session,a.worker_id,state,own)
    deadline=time.monotonic()+min(150,a.duration+60)
    hub_state=None
    while time.monotonic()<deadline:
        for c in comments(root,token,since):
            x=parse(c,session)
            if x and x[0]==hub and x[1].get("endpoint") and x[1].get("ready") is True: hub_state=x[1]; break
        if hub_state: break
        time.sleep(.75)
    if not hub_state: raise TimeoutError("elected router endpoint was not published")
    key=None if is_hub else derive(priv,hub_state["pub"],session,a.worker_id,hub)
    if not is_hub: time.sleep(8)  # allow hub to collect all seven authenticated peer keys
    if is_hub:
        # Wait for all seven peers to publish their ephemeral keys before serving.
        peer_keys={}
        while time.monotonic()<deadline and len(peer_keys)<7:
            for c in comments(root,token,since):
                x=parse(c,session)
                if x and x[0] in chosen and x[0]!=hub:
                    peer_keys[x[0]]=derive(priv,x[1]["pub"],session,x[0],hub)
            time.sleep(.5)
        state["ready"]=True; state["peer_count"]=len(peer_keys)\n        own=publish(root,token,session,hub,state,own)\n        print(f"HUB_READY endpoint={endpoint[0]}:{endpoint[1]} discovered_peers={len(peer_keys)}",flush=True)
        end=time.monotonic()+a.duration; accepted=0; rejected=0
        while time.monotonic()<end:
            try: raw,addr=sock.recvfrom(65535)
            except socket.timeout: continue
            try:
                worker=raw[:64].decode("ascii").strip()
                if worker not in peer_keys: raise ValueError("unknown worker")
                obj=dec(peer_keys[worker],raw[64:],f"{session}:{worker}:to-hub".encode())
                payload=base64.b64decode(obj["payload"],validate=True)
                if hashlib.sha256(payload).hexdigest()!=obj["sha256"]: raise ValueError("payload digest mismatch")
                reply={"seq":obj["seq"],"payload":obj["payload"],"sha256":obj["sha256"],"hub_ns":time.time_ns()}
                packet=worker.encode().ljust(64,b" ")+enc(peer_keys[worker],reply,f"{session}:{worker}:from-hub".encode())
                sock.sendto(packet,addr); accepted+=1
            except Exception:
                rejected+=1
        result={"role":"hub","worker":hub,"endpoint":f"{endpoint[0]}:{endpoint[1]}","authenticated_packets_echoed":accepted,"rejected_packets":rejected,"duration_seconds":a.duration}
        Path(f"hub-spoke-{a.worker_id}.json").write_text(json.dumps(result,indent=2)+"\n")
        print("HUB_SPOKE_RESULT="+json.dumps(result),flush=True)
        if accepted==0: raise RuntimeError("hub received zero authenticated UDP packets")
        return

    # Test several MTU-safe datagram sizes. Each packet is authenticated and echoed.
    target=(hub_state["endpoint"]["ip"],int(hub_state["endpoint"]["port"]))
    results=[]
    for size in (64,256,512,768,900):
        count=200; payload=bytes((i*17+size)&255 for i in range(size))
        pending={}; rtts=[]; start=time.monotonic(); sent=0; received=0
        sock.settimeout(.01)
        for seq in range(count):
            obj={"seq":seq,"payload":base64.b64encode(payload).decode(),"sha256":hashlib.sha256(payload).hexdigest()}
            packet=a.worker_id.encode().ljust(64,b" ")+enc(key,obj,f"{session}:{a.worker_id}:to-hub".encode())
            try: sock.sendto(packet,target); pending[seq]=time.monotonic(); sent+=1
            except OSError: pass
        until=time.monotonic()+4
        while pending and time.monotonic()<until:
            try: raw,_=sock.recvfrom(65535)
            except socket.timeout: continue
            try:
                obj=dec(key,raw[64:],f"{session}:{a.worker_id}:from-hub".encode())
                seq=int(obj["seq"]); body=base64.b64decode(obj["payload"],validate=True)
                if seq in pending and hashlib.sha256(body).hexdigest()==obj["sha256"] and body==payload:
                    rtts.append((time.monotonic()-pending.pop(seq))*1000); received+=1
            except Exception: pass
        elapsed=max(.000001,time.monotonic()-start)
        ordered=sorted(rtts)
        results.append({"payload_bytes":size,"sent":sent,"received":received,
            "loss_pct":round((sent-received)/max(1,sent)*100,2),
            "throughput_mbit_s":round(received*size*8/elapsed/1e6,3),
            "rtt_p50_ms":round(ordered[len(ordered)//2],3) if ordered else None,
            "rtt_p95_ms":round(ordered[min(len(ordered)-1,int(len(ordered)*.95))],3) if ordered else None})
    result={"role":"worker","worker":a.worker_id,"hub":hub,"hub_endpoint":target,"measurements":results}
    Path(f"hub-spoke-{a.worker_id}.json").write_text(json.dumps(result,indent=2)+"\n")
    print("HUB_SPOKE_RESULT="+json.dumps(result,sort_keys=True),flush=True)
    if not any(x["received"] for x in results): raise RuntimeError("no authenticated packets returned from elected router")
    print(f"HUB_SPOKE_WORKER_PASS={a.worker_id} hub={hub}",flush=True)

if __name__=="__main__": main()
