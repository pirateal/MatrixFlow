#!/usr/bin/env python3
"""Two-role MHRF relay integration client; verifies bidirectional payload hashes."""
import argparse, hashlib, json, secrets, time
from urllib.parse import urlencode
from mhrf_relay import get, post

SIZES=(64,4096,65536,1048576)

def wait_receive(base, secret, transfer_id, receiver, nonce, leg):
    path="/receive?"+urlencode({"transfer_id":transfer_id,"receiver":receiver,"nonce":nonce,"leg":leg})
    deadline=time.monotonic()+150
    while time.monotonic()<deadline:
        code, raw=get(base,secret,path)
        if code==200:
            obj=json.loads(raw); payload=bytes.fromhex(obj["payload_hex"])
            if len(payload)!=obj["bytes"] or hashlib.sha256(payload).hexdigest()!=obj["sha256"]:
                raise RuntimeError("payload digest/length mismatch")
            return payload
        if code not in (404,):
            raise RuntimeError("receive failed: HTTP "+str(code))
        time.sleep(1)
    raise TimeoutError("relay receive timed out")

def publish(base,secret,tid,sender,receiver,nonce,leg,payload):
    meta={"transfer_id":tid,"sender":sender,"receiver":receiver,"nonce":nonce,"leg":leg}
    code,raw=post(base,secret,"/publish",payload,{"X-MHRF-Meta":json.dumps(meta)})
    if code!=201: raise RuntimeError("publish failed: HTTP "+str(code))
    obj=json.loads(raw)
    if obj["bytes"]!=len(payload) or obj["sha256"]!=hashlib.sha256(payload).hexdigest():
        raise RuntimeError("relay publish manifest mismatch")

def ack(base,secret,tid,receiver,nonce,leg):
    code,raw=post(base,secret,"/ack",json.dumps({"transfer_id":tid,"receiver":receiver,"nonce":nonce,"leg":leg}).encode())
    if code!=200: raise RuntimeError("ack failed: HTTP "+str(code)+" response="+raw.decode("utf-8","replace")[:300])

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--role",choices=("sender","receiver"),required=True)
    p.add_argument("--base",required=True); p.add_argument("--secret",required=True)
    p.add_argument("--nonce",required=True); p.add_argument("--sender-id",default="worker-x86")
    p.add_argument("--receiver-id",default="worker-arm")
    a=p.parse_args()
    results=[]
    for size in SIZES:
        tid=hashlib.sha256((a.nonce+":"+str(size)).encode()).hexdigest()[:32]
        forward=bytes((i*31+size)%256 for i in range(size))
        reply=bytes((255-i*17+size)%256 for i in range(size))
        start=time.monotonic()
        if a.role=="sender":
            publish(a.base,a.secret,tid,a.sender_id,a.receiver_id,a.nonce,"forward",forward)
            got=wait_receive(a.base,a.secret,tid,a.sender_id,a.nonce,"reply")
            if got!=reply: raise RuntimeError("reply content mismatch")
            ack(a.base,a.secret,tid,a.sender_id,a.nonce,"reply")
        else:
            got=wait_receive(a.base,a.secret,tid,a.receiver_id,a.nonce,"forward")
            if got!=forward: raise RuntimeError("forward content mismatch")
            ack(a.base,a.secret,tid,a.receiver_id,a.nonce,"forward")
            publish(a.base,a.secret,tid,a.receiver_id,a.sender_id,a.nonce,"reply",reply)
        elapsed=max(time.monotonic()-start,1e-9)
        results.append({"bytes_each_direction":size,"roundtrip_seconds":round(elapsed,6),
                        "effective_mib_s":round((2*size/1048576)/elapsed,3),
                        "sha256_verified":True,"transfer_id":tid})
        print("MHRF_RELAY_TRANSFER "+json.dumps(results[-1],sort_keys=True),flush=True)
    print("MHRF_RELAY_RESULT HTTPS_RELAY_PASS role="+a.role,flush=True)

if __name__=="__main__": main()
