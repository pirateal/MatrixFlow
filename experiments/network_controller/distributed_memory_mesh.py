#!/usr/bin/env python3
"""Live MF-vNUMA v0.3: multi-page reads, invalidate-on-write, version checks.

Each of eight workers owns two 4 KiB pages. All peers cache version 0,
owners invalidate every remote copy before committing version 1, and peers
re-read and verify the updated pages over the authenticated MFC1 relay.
This is explicit message-based coherence, not transparent x86 shared memory.
"""
import argparse, hashlib, json, os, sys, time, struct
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from agent import NetworkAgent

PAGE_BYTES=4096
PAGES_PER_WORKER=2
READ="application/vnd.matrixflow.vnuma.read"
PAGE="application/vnd.matrixflow.vnuma.page"
INVALIDATE="application/vnd.matrixflow.vnuma.invalidate"
INVALIDATE_ACK="application/vnd.matrixflow.vnuma.invalidate-ack"

def page_for(worker_id, page_index, version):
    seed=f"MF-vNUMA|{worker_id}|{page_index}|{version}".encode()
    block=hashlib.sha256(seed).digest()
    return (block*((PAGE_BYTES+len(block)-1)//len(block)))[:PAGE_BYTES]

def pack_request(page_index, version):
    return struct.pack("!II", page_index, version)

def unpack_request(payload):
    if len(payload)!=8: raise RuntimeError("invalid page control payload")
    return struct.unpack("!II", payload)

def pack_page(page_index, version, data):
    return struct.pack("!II", page_index, version)+data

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
    cache={}; served_reads=set(); read_responses=set()
    invalidations_served=set(); invalidation_acks=set()
    reread_responses=set(); served_rereads=set()
    started=time.perf_counter()
    try:
        conn=agent.connect("MF-vNUMA-"+a.worker_id)
        if conn.get("protocol")!="MFC1" or conn.get("user_id")!=a.worker_id:
            raise RuntimeError("MFC1 identity handshake mismatch")

        # Phase 1: all nodes read and cache every peer-owned page at version 0.
        for peer in peers:
            for page_index in range(PAGES_PER_WORKER):
                req=f"v{a.run_id}-{me}-read0-{peer}-{page_index}"
                agent.send(peer,pack_request(page_index,0),READ,message_id=req)
        deadline=time.monotonic()+a.timeout
        while len(read_responses)<7*PAGES_PER_WORKER or len(served_reads)<7*PAGES_PER_WORKER:
            if time.monotonic()>deadline:
                raise TimeoutError(f"initial read timeout replies={len(read_responses)} served={len(served_reads)}")
            incoming=agent.receive(min(10,max(1,deadline-time.monotonic())))
            if incoming is None: continue
            meta,payload=incoming; sender=meta.get("from"); kind=meta.get("content_type",""); mid=meta.get("message_id","")
            try:
                if kind==READ:
                    idx,version=unpack_request(payload)
                    if sender not in peers or not 0<=idx<PAGES_PER_WORKER or version!=0: raise RuntimeError("bad initial READ_PAGE")
                    if mid in served_reads: raise RuntimeError("duplicate initial read")
                    agent.send(sender,pack_page(idx,0,page_for(a.worker_id,idx,0)),PAGE,message_id="r"+mid)
                    served_reads.add(mid)
                elif kind==PAGE:
                    if sender not in peers or len(payload)!=8+PAGE_BYTES: raise RuntimeError("bad initial PAGE")
                    idx,version=struct.unpack("!II",payload[:8])
                    expected=f"r"+f"v{a.run_id}-{me}-read0-{sender}-{idx}"
                    if not 0<=idx<PAGES_PER_WORKER or version!=0 or mid!=expected or payload[8:]!=page_for(sender,idx,0):
                        raise RuntimeError("initial page data/version mismatch")
                    key=(sender,idx)
                    if key in cache: raise RuntimeError("duplicate initial page")
                    cache[key]=version; read_responses.add(key)
                else: raise RuntimeError(f"unexpected phase-1 message {kind}")
            finally: agent.acknowledge(mid)

        # Phase 2: each owner invalidates every cached copy before changing version.
        for peer in peers:
            for idx in range(PAGES_PER_WORKER):
                req=f"v{a.run_id}-{me}-inv-{peer}-{idx}"
                agent.send(peer,pack_request(idx,0),INVALIDATE,message_id=req)
        deadline=time.monotonic()+a.timeout
        expected_acks=7*PAGES_PER_WORKER
        while len(invalidation_acks)<expected_acks or len(invalidations_served)<expected_acks:
            if time.monotonic()>deadline:
                raise TimeoutError(f"invalidation timeout acks={len(invalidation_acks)} served={len(invalidations_served)}")
            incoming=agent.receive(min(10,max(1,deadline-time.monotonic())))
            if incoming is None: continue
            meta,payload=incoming; sender=meta.get("from"); kind=meta.get("content_type",""); mid=meta.get("message_id","")
            try:
                if kind==INVALIDATE:
                    idx,old_version=unpack_request(payload)
                    if sender not in peers or not 0<=idx<PAGES_PER_WORKER or old_version!=0: raise RuntimeError("bad INVALIDATE")
                    if mid in invalidations_served: raise RuntimeError("duplicate invalidation")
                    cache.pop((sender,idx),None)
                    agent.send(sender,struct.pack("!I",idx),INVALIDATE_ACK,message_id="a"+mid)
                    invalidations_served.add(mid)
                elif kind==INVALIDATE_ACK:
                    if sender not in peers or len(payload)!=4: raise RuntimeError("bad INVALIDATE_ACK")
                    idx=struct.unpack("!I",payload)[0]
                    expected=f"a"+f"v{a.run_id}-{me}-inv-{sender}-{idx}"
                    if not 0<=idx<PAGES_PER_WORKER or mid!=expected: raise RuntimeError("invalidation ACK correlation mismatch")
                    key=(sender,idx)
                    if key in invalidation_acks: raise RuntimeError("duplicate invalidation ACK")
                    invalidation_acks.add(key)
                else: raise RuntimeError(f"unexpected phase-2 message {kind}")
            finally: agent.acknowledge(mid)

        # Phase 3: invalidations are acknowledged; owner commits version 1.
        versions=[1]*PAGES_PER_WORKER

        # Phase 4: all peers fetch version 1 and verify the changed page bytes.
        for peer in peers:
            for idx in range(PAGES_PER_WORKER):
                req=f"v{a.run_id}-{me}-read1-{peer}-{idx}"
                agent.send(peer,pack_request(idx,1),READ,message_id=req)
        deadline=time.monotonic()+a.timeout
        while len(reread_responses)<expected_acks or len(served_rereads)<expected_acks:
            if time.monotonic()>deadline:
                raise TimeoutError(f"version-1 reread timeout replies={len(reread_responses)} served={len(served_rereads)}")
            incoming=agent.receive(min(10,max(1,deadline-time.monotonic())))
            if incoming is None: continue
            meta,payload=incoming; sender=meta.get("from"); kind=meta.get("content_type",""); mid=meta.get("message_id","")
            try:
                if kind==READ:
                    idx,version=unpack_request(payload)
                    if sender not in peers or not 0<=idx<PAGES_PER_WORKER or version!=1: raise RuntimeError("bad version-1 READ_PAGE")
                    if mid in served_rereads: raise RuntimeError("duplicate version-1 read")
                    agent.send(sender,pack_page(idx,1,page_for(a.worker_id,idx,1)),PAGE,message_id="r"+mid)
                    served_rereads.add(mid)
                elif kind==PAGE:
                    if sender not in peers or len(payload)!=8+PAGE_BYTES: raise RuntimeError("bad version-1 PAGE")
                    idx,version=struct.unpack("!II",payload[:8])
                    expected=f"r"+f"v{a.run_id}-{me}-read1-{sender}-{idx}"
                    if not 0<=idx<PAGES_PER_WORKER or version!=1 or mid!=expected or payload[8:]!=page_for(sender,idx,1):
                        raise RuntimeError("stale or corrupt version-1 page")
                    key=(sender,idx)
                    if key in reread_responses: raise RuntimeError("duplicate version-1 page")
                    reread_responses.add(key)
                else: raise RuntimeError(f"unexpected phase-4 message {kind}")
            finally: agent.acknowledge(mid)

        elapsed=(time.perf_counter()-started)*1000
        print(f"VNUMA_WORKER={a.worker_id}")
        print(f"VNUMA_OWNED_PAGES={PAGES_PER_WORKER}")
        print(f"VNUMA_INITIAL_REMOTE_READS={expected_acks}")
        print(f"VNUMA_INVALIDATIONS_SENT={expected_acks}")
        print(f"VNUMA_INVALIDATIONS_RECEIVED={len(invalidations_served)}")
        print(f"VNUMA_INVALIDATION_ACKS={len(invalidation_acks)}")
        print(f"VNUMA_VERSION1_REMOTE_READS={len(reread_responses)}")
        print("VNUMA_STALE_CACHE_REJECTION=PASS")
        print("VNUMA_PAGE_CHECKSUMS=PASS")
        print("VNUMA_BIDIRECTIONAL=PASS")
        print(f"VNUMA_ELAPSED_MS={elapsed:.2f}")
        return 0
    finally: agent.close()

if __name__=="__main__": raise SystemExit(main())
