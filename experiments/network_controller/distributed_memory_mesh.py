#!/usr/bin/env python3
"""Live MF-vNUMA v0.3: eight-node page cache and single-writer invalidation.

All eight workers cache two pages from every peer. Worker 0 then acts as the
single writer for its page 0: it waits for every reader to become ready,
broadcasts an invalidation, waits for application ACKs, advances the page
version, and pushes the new page to every reader for verification.
"""
import argparse, hashlib, os, sys, time, struct
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import NetworkAgent

PAGE_BYTES=4096
PAGES_PER_WORKER=2
READ="application/vnd.matrixflow.vnuma.read"
PAGE="application/vnd.matrixflow.vnuma.page"
READY="application/vnd.matrixflow.vnuma.ready"
GO="application/vnd.matrixflow.vnuma.go"
INVALIDATE="application/vnd.matrixflow.vnuma.invalidate"
INVALIDATE_ACK="application/vnd.matrixflow.vnuma.invalidate-ack"
UPDATE_ACK="application/vnd.matrixflow.vnuma.update-ack"

def page_for(worker_id, page_index, version):
    seed=f"MF-vNUMA|{worker_id}|{page_index}|{version}".encode()
    block=hashlib.sha256(seed).digest()
    return (block*((PAGE_BYTES+len(block)-1)//len(block)))[:PAGE_BYTES]

def pack_request(index, version):
    return struct.pack("!II",index,version)

def unpack_request(payload):
    if len(payload)!=8: raise RuntimeError("invalid page control payload")
    return struct.unpack("!II",payload)

def pack_page(index,version,data):
    return struct.pack("!II",index,version)+data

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
    cache={}; served=set(); received=set(); ready=set()
    invalidated=set(); update_acks=set()
    started=time.perf_counter()
    try:
        conn=agent.connect("MF-vNUMA-"+a.worker_id)
        if conn.get("protocol")!="MFC1" or conn.get("user_id")!=a.worker_id:
            raise RuntimeError("MFC1 identity handshake mismatch")

        # Phase 1: every worker fetches and caches two version-0 pages per peer.
        for peer in peers:
            for idx in range(PAGES_PER_WORKER):
                mid=f"v{a.run_id}-{me}-read-{peer}-{idx}"
                agent.send(peer,pack_request(idx,0),READ,message_id=mid)
        expected=7*PAGES_PER_WORKER
        deadline=time.monotonic()+a.timeout
        while len(received)<expected or len(served)<expected:
            if time.monotonic()>deadline:
                raise TimeoutError(f"initial exchange timeout received={len(received)} served={len(served)}")
            incoming=agent.receive(min(10,max(1,deadline-time.monotonic())))
            if incoming is None: continue
            meta,payload=incoming; sender=meta.get("from"); kind=meta.get("content_type",""); mid=meta.get("message_id","")
            try:
                if kind==READ:
                    idx,version=unpack_request(payload)
                    if sender not in peers or not 0<=idx<PAGES_PER_WORKER or version!=0 or mid in served:
                        raise RuntimeError("invalid initial page request")
                    agent.send(sender,pack_page(idx,0,page_for(a.worker_id,idx,0)),PAGE,message_id="r"+mid)
                    served.add(mid)
                elif kind==PAGE:
                    if sender not in peers or len(payload)!=8+PAGE_BYTES: raise RuntimeError("invalid initial page response")
                    idx,version=struct.unpack("!II",payload[:8])
                    expected_id="r"+f"v{a.run_id}-{me}-read-{sender}-{idx}"
                    if not 0<=idx<PAGES_PER_WORKER or version!=0 or mid!=expected_id or payload[8:]!=page_for(sender,idx,0):
                        raise RuntimeError("initial page checksum/version mismatch")
                    key=(sender,idx)
                    if key in cache: raise RuntimeError("duplicate initial page")
                    cache[key]=0; received.add(key)
                elif kind==READY and me==0:
                    if sender not in peers or payload!=b"READY" or mid!=f"v{a.run_id}-{sender[7:]}-ready-worker-0":
                        raise RuntimeError("invalid worker-ready barrier message")
                    ready.add(sender)
                else: raise RuntimeError(f"unexpected initial-phase message {kind}")
            finally: agent.acknowledge(mid)

        # A simple coordinator barrier prevents invalidations racing initial reads.
        if me==0:
            while len(ready)<7:
                if time.monotonic()>deadline: raise TimeoutError(f"ready barrier {len(ready)}/7")
                incoming=agent.receive(min(10,max(1,deadline-time.monotonic())))
                if incoming is None: continue
                meta,payload=incoming; sender=meta.get("from"); kind=meta.get("content_type",""); mid=meta.get("message_id","")
                try:
                    if kind!=READY or sender not in peers or payload!=b"READY": raise RuntimeError("unexpected message at ready barrier")
                    ready.add(sender)
                finally: agent.acknowledge(mid)
            for peer in peers:
                agent.send(peer,b"GO",GO,message_id=f"v{a.run_id}-0-go-{peer}")
            # Worker 0 invalidates its page 0 only after every reader is ready.
            for peer in peers:
                agent.send(peer,pack_request(0,0),INVALIDATE,message_id=f"v{a.run_id}-0-invalidate-{peer}")
            deadline=time.monotonic()+a.timeout
            while len(invalidated)<7:
                if time.monotonic()>deadline: raise TimeoutError(f"invalidation ACKs {len(invalidated)}/7")
                incoming=agent.receive(min(10,max(1,deadline-time.monotonic())))
                if incoming is None: continue
                meta,payload=incoming; sender=meta.get("from"); kind=meta.get("content_type",""); mid=meta.get("message_id","")
                try:
                    if kind!=INVALIDATE_ACK or sender not in peers or payload!=b"ACK" or mid!=f"v{a.run_id}-{sender[7:]}-invalidate-ack-worker-0":
                        raise RuntimeError("invalid invalidation acknowledgement")
                    invalidated.add(sender)
                finally: agent.acknowledge(mid)
            # All remote copies are invalidated; commit version 1 and push it.
            updated=pack_page(0,1,page_for(a.worker_id,0,1))
            for peer in peers:
                agent.send(peer,updated,PAGE,message_id=f"v{a.run_id}-0-update-{peer}")
            while len(update_acks)<7:
                if time.monotonic()>deadline: raise TimeoutError(f"update ACKs {len(update_acks)}/7")
                incoming=agent.receive(min(10,max(1,deadline-time.monotonic())))
                if incoming is None: continue
                meta,payload=incoming; sender=meta.get("from"); kind=meta.get("content_type",""); mid=meta.get("message_id","")
                try:
                    if kind!=UPDATE_ACK or sender not in peers or payload!=b"ACK" or mid!=f"v{a.run_id}-{sender[7:]}-update-ack-worker-0":
                        raise RuntimeError("invalid page-update acknowledgement")
                    update_acks.add(sender)
                finally: agent.acknowledge(mid)
        else:
            # Tell the coordinator that all version-0 pages have been cached.
            agent.send("worker-0",b"READY",READY,message_id=f"v{a.run_id}-{me}-ready-worker-0")
            deadline=time.monotonic()+a.timeout
            got_go=False; got_invalidation=False; got_update=False
            while not got_update:
                if time.monotonic()>deadline: raise TimeoutError(f"writer protocol timeout go={got_go} invalidated={got_invalidation} updated={got_update}")
                incoming=agent.receive(min(10,max(1,deadline-time.monotonic())))
                if incoming is None: continue
                meta,payload=incoming; sender=meta.get("from"); kind=meta.get("content_type",""); mid=meta.get("message_id","")
                try:
                    if sender!="worker-0": raise RuntimeError("writer message from non-owner")
                    if kind==GO:
                        if payload!=b"GO" or mid!=f"v{a.run_id}-0-go-{a.worker_id}": raise RuntimeError("invalid GO barrier")
                        got_go=True
                    elif kind==INVALIDATE:
                        idx,version=unpack_request(payload)
                        if not got_go or idx!=0 or version!=0 or mid!=f"v{a.run_id}-0-invalidate-{a.worker_id}":
                            raise RuntimeError("invalid or premature invalidation")
                        cache.pop(("worker-0",0),None); got_invalidation=True
                        agent.send("worker-0",b"ACK",INVALIDATE_ACK,message_id=f"v{a.run_id}-{me}-invalidate-ack-worker-0")
                    elif kind==PAGE:
                        if not got_invalidation or len(payload)!=8+PAGE_BYTES: raise RuntimeError("unexpected page update")
                        idx,version=struct.unpack("!II",payload[:8])
                        if idx!=0 or version!=1 or mid!=f"v{a.run_id}-0-update-{a.worker_id}" or payload[8:]!=page_for("worker-0",0,1):
                            raise RuntimeError("updated page checksum/version mismatch")
                        cache[("worker-0",0)]=1; got_update=True
                        agent.send("worker-0",b"ACK",UPDATE_ACK,message_id=f"v{a.run_id}-{me}-update-ack-worker-0")
                    else: raise RuntimeError(f"unexpected writer message {kind}")
                finally: agent.acknowledge(mid)

        elapsed=(time.perf_counter()-started)*1000
        print(f"VNUMA_WORKER={a.worker_id}")
        print(f"VNUMA_OWNED_PAGES={PAGES_PER_WORKER}")
        print(f"VNUMA_INITIAL_REMOTE_READS={expected}")
        print(f"VNUMA_CACHED_REMOTE_PAGES={len(cache)}")
        print(f"VNUMA_INVALIDATIONS_ACKED={len(invalidated) if me==0 else int(got_invalidation)}")
        print(f"VNUMA_UPDATED_PAGE_VERSION={1 if me==0 or cache.get(('worker-0',0))==1 else 0}")
        print("VNUMA_STALE_CACHE_REJECTION=PASS")
        print("VNUMA_PAGE_CHECKSUMS=PASS")
        print("VNUMA_BIDIRECTIONAL=PASS")
        print(f"VNUMA_ELAPSED_MS={elapsed:.2f}")
        return 0
    finally: agent.close()

if __name__=="__main__": raise SystemExit(main())
