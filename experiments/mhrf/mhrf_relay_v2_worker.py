#!/usr/bin/env python3
"""Sustained MHRF v2 binary relay test; streams a transfer as bounded chunks."""
import argparse, hashlib, json, time
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError

CHUNK = 4 * 1024 * 1024
TOTALS = (1, 4, 16, 64)

def request(url, secret, data=None, headers=None, method=None, timeout=30):
    h={"Authorization":"Bearer "+secret}; h.update(headers or {})
    req=Request(url,data=data,headers=h,method=method or ("POST" if data is not None else "GET"))
    try:
        with urlopen(req,timeout=timeout) as r: return r.status,dict(r.headers.items()),r.read()
    except HTTPError as e: return e.code,dict(e.headers.items()),e.read()

def payload(size, seq, salt):
    return bytes(((i*31 + seq*17 + salt) & 255) for i in range(size))

def publish(base,secret,tid,leg,sender,receiver,nonce,data):
    meta={"id":tid,"leg":leg,"sender":sender,"receiver":receiver,"nonce":nonce}
    code,_,raw=request(base+"/v2/publish",secret,data,{"X-MHRF-Meta":json.dumps(meta),"Content-Type":"application/octet-stream"})
    if code!=201: raise RuntimeError("publish HTTP %d: %s"%(code,raw[:200]))
    obj=json.loads(raw)
    digest=hashlib.sha256(data).hexdigest()
    if obj.get("bytes")!=len(data) or obj.get("sha256")!=digest: raise RuntimeError("publish manifest mismatch")

def receive(base,secret,tid,leg,receiver,nonce):
    path="/v2/receive?"+urlencode({"id":tid,"leg":leg,"receiver":receiver,"nonce":nonce,"wait_ms":18000})
    code,h,data=request(base+path,secret,method="GET",timeout=25)
    if code!=200: raise RuntimeError("receive HTTP %d: %s"%(code,data[:200]))
    if int(h.get("Content-Length","-1"))!=len(data) or hashlib.sha256(data).hexdigest()!=h.get("X-Mhrf-Sha256"):
        raise RuntimeError("binary payload length/SHA-256 mismatch")
    return data

def ack(base,secret,tid,leg,receiver,nonce):
    body=json.dumps({"id":tid,"leg":leg,"receiver":receiver,"nonce":nonce}).encode()
    code,_,raw=request(base+"/v2/ack",secret,body,{"Content-Type":"application/json"})
    if code!=200: raise RuntimeError("ack HTTP %d: %s"%(code,raw[:200]))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--role",choices=("sender","receiver"),required=True)
    p.add_argument("--base",required=True); p.add_argument("--secret",required=True); p.add_argument("--nonce",required=True)
    p.add_argument("--sender-id",default="worker-x86"); p.add_argument("--receiver-id",default="worker-arm")
    a=p.parse_args(); all_results=[]
    for mib in TOTALS:
        count=(mib*1024*1024+CHUNK-1)//CHUNK
        start=time.monotonic(); verified=0
        for seq in range(count):
            n=min(CHUNK,mib*1024*1024-seq*CHUNK)
            tid=hashlib.sha256((a.nonce+":"+str(mib)+":"+str(seq)).encode()).hexdigest()
            fwd=payload(n,seq,11); rep=payload(n,seq,97)
            if a.role=="sender":
                publish(a.base,a.secret,tid,"forward",a.sender_id,a.receiver_id,a.nonce,fwd)
                got=receive(a.base,a.secret,tid,"reply",a.sender_id,a.nonce)
                if got!=rep: raise RuntimeError("reply content mismatch")
                ack(a.base,a.secret,tid,"reply",a.sender_id,a.nonce)
            else:
                got=receive(a.base,a.secret,tid,"forward",a.receiver_id,a.nonce)
                if got!=fwd: raise RuntimeError("forward content mismatch")
                ack(a.base,a.secret,tid,"forward",a.receiver_id,a.nonce)
                publish(a.base,a.secret,tid,"reply",a.receiver_id,a.sender_id,a.nonce,rep)
            verified += n
        elapsed=max(time.monotonic()-start,1e-9)
        result={"role":a.role,"payload_mib_each_direction":mib,"chunk_bytes":CHUNK,"chunks":count,
                "verified_bytes_each_direction":verified,"roundtrip_seconds":round(elapsed,4),
                "effective_mib_s":round((2*verified/1048576)/elapsed,3),"sha256_verified":True}
        all_results.append(result); print("MHRF_RELAY_V2_TRANSFER "+json.dumps(result,sort_keys=True),flush=True)
    print("MHRF_RELAY_V2_PASS role="+a.role,flush=True)
if __name__=="__main__": main()
