#!/usr/bin/env python3
"""Live 8-runner page-owner exchange over the MatrixFlow MFC1 relay.

Each worker owns one 4 KiB page. Every other worker requests that page,
receives the exact bytes, verifies them, and acknowledges the MFC1 frame.
This validates remote page transport, not transparent shared-memory loads.
"""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import NetworkAgent

PAGE_BYTES=4096
def page_for(worker_id):
    seed=("MF-vNUMA|"+worker_id).encode()
    block=hashlib.sha256(seed).digest()
    return (block*((PAGE_BYTES+len(block)-1)//len(block)))[:PAGE_BYTES]

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--url",required=True); p.add_argument("--worker-id",required=True)
    p.add_argument("--run-id",required=True); p.add_argument("--timeout",type=float,default=240)
    a=p.parse_args()
    ids=[f"worker-{i}" for i in range(8)]
    if a.worker_id not in ids: p.error("worker ID must be worker-0 through worker-7")
    token=os.environ.get("MFC_TOKEN","")
    if token.count(".")!=2: p.error("MFC_TOKEN must be a GitHub Actions OIDC JWT")
    me=int(a.worker_id.rsplit("-",1)[1]); peers=[x for x in ids if x!=a.worker_id]
    agent=NetworkAgent(a.url,a.worker_id,token,timeout=30)
    requests=set(); responses=set(); served=set(); started=time.perf_counter()
    try:
        conn=agent.connect("MF-vNUMA-"+a.worker_id)
        if conn.get("protocol")!="MFC1" or conn.get("user_id")!=a.worker_id:
            raise RuntimeError("MFC1 identity handshake mismatch")
        # Ask each remote page owner for its complete 4 KiB page.
        for peer in peers:
            req=f"v{a.run_id}-{me}-get-{peer}"
            payload=json.dumps({"op":"READ_PAGE","page_owner":peer,"request_id":req},
                               separators=(",",":")).encode()
            agent.send(peer,payload,"application/vnd.matrixflow.vnuma.read",
                       message_id=req)
            requests.add((peer,req))
        deadline=time.monotonic()+a.timeout
        while len(responses)<7 or len(served)<7:
            if time.monotonic()>deadline:
                raise TimeoutError(f"timeout responses={len(responses)}/7 served={len(served)}/7")
            incoming=agent.receive(min(10,max(1,deadline-time.monotonic())))
            if incoming is None: continue
            meta,payload=incoming
            sender=meta.get("from"); kind=meta.get("content_type","")
            mid=meta.get("message_id","")
            try:
                if kind=="application/vnd.matrixflow.vnuma.read":
                    req=json.loads(payload.decode())
                    if req.get("op")!="READ_PAGE" or req.get("page_owner")!=a.worker_id:
                        raise RuntimeError("invalid page-read request")
                    if sender not in peers or req.get("request_id")!=mid:
                        raise RuntimeError("request identity mismatch")
                    if sender in served: raise RuntimeError("duplicate page request")
                    reply_id="r"+mid
                    agent.send(sender,page_for(a.worker_id),
                               "application/vnd.matrixflow.vnuma.page",message_id=reply_id)
                    served.add(sender)
                elif kind=="application/vnd.matrixflow.vnuma.page":
                    expected=("r"+f"v{a.run_id}-{me}-get-{sender}")
                    if sender not in peers or mid!=expected or payload!=page_for(sender):
                        raise RuntimeError(f"remote page mismatch sender={sender} id_ok={mid==expected} len={len(payload)} sha={hashlib.sha256(payload).hexdigest()} expected_sha={hashlib.sha256(page_for(sender)).hexdigest()}")
                    if sender in responses: raise RuntimeError("duplicate page response")
                    responses.add(sender)
                else:
                    raise RuntimeError("unexpected MFC1 content type")
            finally:
                agent.acknowledge(mid)
        elapsed=(time.perf_counter()-started)*1000
        print(f"VNUMA_WORKER={a.worker_id}")
        print("VNUMA_PAGE_OWNER=PASS")
        print("VNUMA_REMOTE_PAGE_READS=7")
        print("VNUMA_REMOTE_PAGE_BYTES="+str(7*PAGE_BYTES))
        print("VNUMA_PAGE_CHECKSUMS=PASS")
        print("VNUMA_BIDIRECTIONAL=PASS")
        print(f"VNUMA_ELAPSED_MS={elapsed:.2f}")
        return 0
    finally: agent.close()
if __name__=="__main__": raise SystemExit(main())
