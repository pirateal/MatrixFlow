#!/usr/bin/env python3
"""Eight-node authenticated direct-UDP mesh qualification for Cache Hunter.

GitHub issue comments are control-plane rendezvous only. Application probes
travel directly over UDP between runner endpoints; no public TCP ingress or
payload relay is used. This is a connectivity qualification, not an IP tunnel.
"""
import argparse, base64, hashlib, hmac, json, os, secrets, socket, struct
import time, urllib.parse, urllib.request
from pathlib import Path
from datetime import datetime, timezone
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

API = "https://api.github.com"
ISSUE = 526
MARKER = "<!-- MF-DIRECT-MESH-1 "
STUN_HOST, STUN_PORT = "stun.l.google.com", 19302
MAGIC = 0x2112A442
COOKIE = struct.pack("!I", MAGIC)

def api(method, url, token, payload=None):
    raw = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=raw, method=method, headers={
        "Accept":"application/vnd.github+json", "Authorization":"Bearer "+token,
        "X-GitHub-Api-Version":"2022-11-28", "Content-Type":"application/json",
        "User-Agent":"MatrixFlow-Direct-Mesh/1"})
    with urllib.request.urlopen(req, timeout=20) as r:
        data = r.read()
        return json.loads(data) if data else {}

def stun(sock):
    tx = secrets.token_bytes(12)
    sock.sendto(struct.pack("!HH",1,0)+COOKIE+tx, (socket.gethostbyname(STUN_HOST),STUN_PORT))
    end=time.monotonic()+10
    while time.monotonic()<end:
        sock.settimeout(max(.1,end-time.monotonic()))
        data,_=sock.recvfrom(2048)
        if len(data)<20: continue
        typ,n=struct.unpack("!HH",data[:4])
        if typ!=0x0101 or data[4:8]!=COOKIE or data[8:20]!=tx: continue
        pos=20
        while pos+4<=min(len(data),20+n):
            attr,size=struct.unpack("!HH",data[pos:pos+4]); v=data[pos+4:pos+4+size]
            if len(v)!=size: break
            if attr==0x0020 and size>=8 and v[1]==1:
                port=struct.unpack("!H",v[2:4])[0]^(MAGIC>>16)
                ip=bytes(x^y for x,y in zip(v[4:8],COOKIE))
                return socket.inet_ntop(socket.AF_INET,ip),port
            pos+=4+((size+3)&~3)
    raise TimeoutError("STUN mapped endpoint unavailable")

def derive(priv, peer_pub, session, a, b):
    shared=priv.exchange(X25519PublicKey.from_public_bytes(base64.b64decode(peer_pub)))
    salt=hashlib.sha256(f"MatrixFlow/{session}/{','.join(sorted((a,b)))}".encode()).digest()
    return HKDF(algorithm=hashes.SHA256(),length=32,salt=salt,
                info=b"MatrixFlow/direct-udp-mesh/v1").derive(shared)

def seal(value,key,aad):
    nonce=secrets.token_bytes(12)
    raw=json.dumps(value,sort_keys=True,separators=(",",":")).encode()
    return base64.b64encode(nonce+AESGCM(key).encrypt(nonce,raw,aad)).decode()

def unseal(value,key,aad):
    raw=base64.b64decode(value,validate=True)
    return json.loads(AESGCM(key).decrypt(raw[:12],raw[12:],aad))

def read_comments(root, token, since):
    query=urllib.parse.urlencode({"per_page":100,"since":since})
    return api("GET",f"{root}/issues/{ISSUE}/comments?{query}",token)

def parse_comment(comment, session):
    body=comment.get("body","")
    if comment.get("user",{}).get("login")!="github-actions[bot]" or MARKER not in body: return None
    try:
        head, raw=body.split("-->",1)
        meta=head.split(MARKER,1)[1].strip().split()
        run=meta[0]; worker=meta[1]
        value=json.loads(raw.strip())
        if run!=session or value.get("session")!=session or value.get("worker")!=worker: return None
        return worker,value,comment["id"]
    except Exception: return None

def publish(root,token,comment_id,session,worker,state):
    body=MARKER+session+" "+worker+" -->\n"+json.dumps(state,sort_keys=True,separators=(",",":"))
    if comment_id is None:
        result=api("POST",root+f"/issues/{ISSUE}/comments",token,{"body":body})
        return result["id"]
    api("PATCH",f"{root}/issues/comments/{comment_id}",token,{"body":body})
    return comment_id

def packet(key,session,src,dst,kind,seq,payload=b""):
    obj={"v":1,"session":session,"src":src,"dst":dst,"kind":kind,"seq":seq,
         "payload":base64.b64encode(payload).decode(),"sha256":hashlib.sha256(payload).hexdigest()}
    raw=json.dumps(obj,sort_keys=True,separators=(",",":")).encode()
    obj["mac"]=hmac.new(key,raw,hashlib.sha256).hexdigest()
    return json.dumps(obj,sort_keys=True,separators=(",",":")).encode()

def verify(raw,key,session,src,dst):
    try:
        obj=json.loads(raw); mac=obj.pop("mac")
        canonical=json.dumps(obj,sort_keys=True,separators=(",",":")).encode()
        payload=base64.b64decode(obj["payload"],validate=True)
        return (obj.get("v")==1 and obj.get("session")==session and obj.get("src")==src
            and obj.get("dst")==dst and hmac.compare_digest(mac,hmac.new(key,canonical,hashlib.sha256).hexdigest())
            and hashlib.sha256(payload).hexdigest()==obj.get("sha256")),obj
    except Exception: return False,{}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--worker-id",required=True)
    p.add_argument("--reports-dir",default="mesh-reports")
    p.add_argument("--duration",type=int,default=12)
    a=p.parse_args()
    if not 5<=a.duration<=30: p.error("duration must be 5..30 seconds")
    reports=[json.loads(x.read_text()) for x in sorted(Path(a.reports_dir).glob("candidate-*.json"))]
    chosen=sorted({str(x["worker_id"]) for x in reports if x.get("acquisition_target",{}).get("qualified")})[:8]
    if len(chosen)!=8: raise RuntimeError(f"expected 8 qualified reports, found {len(chosen)}")
    if a.worker_id not in chosen:
        print(f"MESH_NOT_SELECTED worker={a.worker_id} selected={chosen}")
        return
    token=os.environ.get("GITHUB_TOKEN") or os.environ["GH_TOKEN"]
    repo=os.environ["GITHUB_REPOSITORY"]; run=os.environ["GITHUB_RUN_ID"]
    attempt=os.environ.get("GITHUB_RUN_ATTEMPT","1"); session=f"{run}-{attempt}"
    root=f"{API}/repos/{repo}"
    runmeta=api("GET",root+f"/actions/runs/{run}",token)
    if str(runmeta.get("id"))!=run or runmeta.get("head_sha")!=os.environ.get("GITHUB_SHA"):
        raise PermissionError("run identity validation failed")
    jobs=api("GET",root+f"/actions/runs/{run}/jobs?per_page=100",token).get("jobs",[])
    own=f"Candidate {a.worker_id} (ubuntu-24.04)"
    if not any(j.get("name")==own and j.get("status")=="in_progress" for j in jobs):
        raise PermissionError("this runner is not an active selected candidate job")
    created=runmeta["created_at"]
    since=(datetime.fromisoformat(created.replace("Z","+00:00"))).isoformat(timespec="seconds").replace("+00:00","Z")
    sock=socket.socket(socket.AF_INET,socket.SOCK_DGRAM); sock.bind(("0.0.0.0",0))
    endpoint={"ip":None,"port":None}
    endpoint["ip"],endpoint["port"]=stun(sock)
    priv=X25519PrivateKey.generate()
    pub=base64.b64encode(priv.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)).decode()
    state={"session":session,"worker":a.worker_id,"pub":pub,"sealed":{}}
    comments=read_comments(root,token,since)
    own_comment=None
    for c in comments:
        parsed=parse_comment(c,session)
        if parsed and parsed[0]==a.worker_id: own_comment=parsed[2]
    own_comment=publish(root,token,own_comment,session,a.worker_id,state)
    deadline=time.monotonic()+180
    peer_records={}
    while time.monotonic()<deadline:
        for c in read_comments(root,token,since):
            parsed=parse_comment(c,session)
            if parsed and parsed[0] in chosen and parsed[0]!=a.worker_id:
                peer_records[parsed[0]]=parsed[1]
        if len(peer_records)==7: break
        time.sleep(1)
    if len(peer_records)!=7: raise TimeoutError(f"only discovered {len(peer_records)}/7 peers")
    keys={peer:derive(priv,record["pub"],session,a.worker_id,peer) for peer,record in peer_records.items()}
    sealed={}
    for peer,key in keys.items():
        aad=f"{session}:{a.worker_id}:{peer}".encode()
        sealed[peer]=seal(endpoint,key,aad)
    state["sealed"]=sealed
    own_comment=publish(root,token,own_comment,session,a.worker_id,state)
    peer_endpoints={}
    while time.monotonic()<deadline:
        for c in read_comments(root,token,since):
            parsed=parse_comment(c,session)
            if not parsed or parsed[0] not in chosen or parsed[0]==a.worker_id: continue
            peer,value,_=parsed
            enc=value.get("sealed",{}).get(a.worker_id)
            if not enc: continue
            try:
                aad=f"{session}:{peer}:{a.worker_id}".encode()
                peer_endpoints[peer]=unseal(enc,keys[peer],aad)
            except Exception: continue
        if len(peer_endpoints)==7: break
        time.sleep(1)
    if len(peer_endpoints)!=7: raise TimeoutError(f"only received {len(peer_endpoints)}/7 encrypted endpoints")
    # All nodes choose the same next 20-second boundary, with 10 seconds of lead time.
    punch_at=(int(time.time()/20)+2)*20
    print(json.dumps({"event":"mesh_punch_scheduled","worker":a.worker_id,"peers":7,"punch_at":punch_at}),flush=True)
    while time.time()<punch_at: time.sleep(min(.25,punch_at-time.time()))
    payload=bytes((i*31+17)&255 for i in range(128))
    sent={peer:{} for peer in chosen if peer!=a.worker_id}
    received={peer:set() for peer in chosen if peer!=a.worker_id}
    acked={peer:set() for peer in chosen if peer!=a.worker_id}
    rtts={peer:[] for peer in chosen if peer!=a.worker_id}
    invalid=0; start=time.monotonic(); end=start+a.duration; seq=0; next_send=start
    sock.settimeout(.02)
    while time.monotonic()<end:
        now=time.monotonic()
        if now>=next_send:
            seq+=1
            for peer,ep in peer_endpoints.items():
                sent[peer][seq]=now
                sock.sendto(packet(keys[peer],session,a.worker_id,peer,"probe",seq,payload),(ep["ip"],int(ep["port"])))
            next_send=now+.15
        try: raw,addr=sock.recvfrom(4096)
        except socket.timeout: continue
        try: obj=json.loads(raw); peer=obj.get("src")
        except Exception: invalid+=1; continue
        if peer not in keys: invalid+=1; continue
        ok,obj=verify(raw,keys[peer],session,peer,a.worker_id)
        if not ok: invalid+=1; continue
        if obj["kind"]=="probe":
            received[peer].add(obj["seq"])
            ep=peer_endpoints[peer]
            sock.sendto(packet(keys[peer],session,a.worker_id,peer,"ack",obj["seq"],b"ACK"),(ep["ip"],int(ep["port"])))
        elif obj["kind"]=="ack":
            acked[peer].add(obj["seq"])
            if obj["seq"] in sent[peer]: rtts[peer].append((time.monotonic()-sent[peer][obj["seq"]])*1000)
    endpoint_ips=[endpoint["ip"]]+[item["ip"] for item in peer_endpoints.values()]
    result={"schema":"matrixflow.direct-udp-mesh.v1","session":session,"worker":a.worker_id,
        "selected_workers":chosen,"peers":{},"invalid_packets":invalid,"duration_seconds":a.duration,
        "payload_bytes":len(payload),"punch_at":punch_at,
        "unique_public_ipv4_count":len(set(endpoint_ips)),
        "same_public_ipv4_peer_count":sum(1 for item in peer_endpoints.values() if item["ip"]==endpoint["ip"]),
        "transport":"direct UDP; GitHub issue comments control-plane only"}
    for peer in sorted(keys):
        count=len(sent[peer]); got=len(received[peer]); ack=len(acked[peer])
        result["peers"][peer]={"sent":count,"received":got,"acks":ack,
            "receive_pct":round(got/max(1,count)*100,2),"ack_pct":round(ack/max(1,count)*100,2),
            "rtt_p50_ms":round(sorted(rtts[peer])[len(rtts[peer])//2],2) if rtts[peer] else None,
            "rtt_p95_ms":round(sorted(rtts[peer])[min(len(rtts[peer])-1,int(len(rtts[peer])*.95))],2) if rtts[peer] else None}
    out=Path(f"direct-mesh-{a.worker_id}.json"); out.write_text(json.dumps(result,indent=2)+"\n")
    print("DIRECT_MESH_RESULT="+json.dumps(result,sort_keys=True),flush=True)
    if invalid or any(x["acks"]==0 for x in result["peers"].values()):
        raise RuntimeError("direct mesh qualification failed: invalid packets or a peer with zero authenticated ACKs")
    print(f"DIRECT_MESH_NODE_PASS={a.worker_id} peers=7",flush=True)

if __name__=="__main__": main()
