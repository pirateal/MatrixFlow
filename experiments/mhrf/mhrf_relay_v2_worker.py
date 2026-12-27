#!/usr/bin/env python3
"""MHRF v3 persistent-connection binary relay benchmark."""
import argparse, hashlib, http.client, json, ssl, time
from urllib.parse import urlencode, urlsplit

CHUNK = 4 * 1024 * 1024
TOTALS = (1, 4, 16, 64)

class Client:
    def __init__(self, base, secret):
        u=urlsplit(base)
        if u.scheme != "https" or not u.hostname:
            raise ValueError("relay URL must be HTTPS")
        self.prefix=u.path.rstrip("/")
        self.conn=http.client.HTTPSConnection(u.hostname,u.port or 443,timeout=30,context=ssl.create_default_context())
        self.secret=secret
    def request(self,path,data=None,headers=None,method=None,timeout=30):
        h={"Authorization":"Bearer "+self.secret,"Connection":"keep-alive"}
        h.update(headers or {})
        self.conn.timeout=timeout
        self.conn.request(method or ("POST" if data is not None else "GET"),self.prefix+path,body=data,headers=h)
        r=self.conn.getresponse()
        return r.status,{k.lower():v for k,v in r.getheaders()},r.read()
    def close(self):
        self.conn.close()

def payload(size,seq,salt):
    return bytes(((i*31+seq*17+salt)&255) for i in range(size))

def publish(c,tid,leg,sender,receiver,nonce,data):
    meta={"id":tid,"leg":leg,"sender":sender,"receiver":receiver,"nonce":nonce}
    code,_,raw=c.request("/v2/publish",data,{"X-MHRF-Meta":json.dumps(meta),"Content-Type":"application/octet-stream"})
    if code!=201: raise RuntimeError("publish HTTP %d: %s"%(code,raw[:200]))
    obj=json.loads(raw)
    if obj.get("bytes")!=len(data) or obj.get("sha256")!=hashlib.sha256(data).hexdigest():
        raise RuntimeError("publish manifest mismatch")

def receive(c,tid,leg,receiver,nonce):
    path="/v2/receive?"+urlencode({"id":tid,"leg":leg,"receiver":receiver,"nonce":nonce,"wait_ms":18000})
    code,h,data=c.request(path,method="GET",timeout=25)
    if code!=200: raise RuntimeError("receive HTTP %d: %s"%(code,data[:200]))
    if int(h.get("content-length","-1"))!=len(data) or hashlib.sha256(data).hexdigest()!=h.get("x-mhrf-sha256"):
        raise RuntimeError("binary payload length/SHA-256 mismatch")
    return data

def ack(c,tid,leg,receiver,nonce):
    body=json.dumps({"id":tid,"leg":leg,"receiver":receiver,"nonce":nonce}).encode()
    code,_,raw=c.request("/v2/ack",body,{"Content-Type":"application/json"})
    if code!=200: raise RuntimeError("ack HTTP %d: %s"%(code,raw[:200]))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--role",choices=("sender","receiver"),required=True)
    p.add_argument("--base",required=True); p.add_argument("--secret",required=True); p.add_argument("--nonce",required=True)
    p.add_argument("--sender-id",default="worker-x86"); p.add_argument("--receiver-id",default="worker-arm")
    a=p.parse_args(); c=Client(a.base,a.secret)
    try:
        for mib in TOTALS:
            count=(mib*1024*1024+CHUNK-1)//CHUNK
            start=time.monotonic(); upload_s=download_s=0.0; verified=0
            for seq in range(count):
                n=min(CHUNK,mib*1024*1024-seq*CHUNK)
                tid=hashlib.sha256((a.nonce+":"+str(mib)+":"+str(seq)).encode()).hexdigest()
                fwd=payload(n,seq,11); rep=payload(n,seq,97)
                if a.role=="sender":
                    t=time.monotonic(); publish(c,tid,"forward",a.sender_id,a.receiver_id,a.nonce,fwd); upload_s+=time.monotonic()-t
                    t=time.monotonic(); got=receive(c,tid,"reply",a.sender_id,a.nonce); download_s+=time.monotonic()-t
                    if got!=rep: raise RuntimeError("reply content mismatch")
                    ack(c,tid,"reply",a.sender_id,a.nonce)
                else:
                    t=time.monotonic(); got=receive(c,tid,"forward",a.receiver_id,a.nonce); download_s+=time.monotonic()-t
                    if got!=fwd: raise RuntimeError("forward content mismatch")
                    ack(c,tid,"forward",a.receiver_id,a.nonce)
                    t=time.monotonic(); publish(c,tid,"reply",a.receiver_id,a.sender_id,a.nonce,rep); upload_s+=time.monotonic()-t
                verified+=n
            elapsed=max(time.monotonic()-start,1e-9)
            result={"role":a.role,"payload_mib_each_direction":mib,"chunk_bytes":CHUNK,"chunks":count,
                    "verified_bytes_each_direction":verified,"roundtrip_seconds":round(elapsed,4),
                    "upload_seconds":round(upload_s,4),"download_seconds":round(download_s,4),
                    "upload_mib_s":round(mib/max(upload_s,1e-9),3),"download_mib_s":round(mib/max(download_s,1e-9),3),
                    "effective_mib_s":round((2*verified/1048576)/elapsed,3),"persistent_https_connection":True,
                    "sha256_verified":True}
            print("MHRF_RELAY_V3_TRANSFER "+json.dumps(result,sort_keys=True),flush=True)
        print("MHRF_RELAY_V3_PASS role="+a.role,flush=True)
    finally:
        c.close()
if __name__=="__main__": main()
