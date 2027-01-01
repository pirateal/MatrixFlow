#!/usr/bin/env python3
"""Two-hour SQLite task-queue endurance test with concurrent FP4 workers."""
from __future__ import annotations
import argparse, hashlib, json, os, random, sqlite3, tempfile, threading, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from pool_manager import HardwarePool
from worker import WorkerRuntime

def inventory(arch):
    return {"cpu":{"architecture":arch,"cache":[{"level":3,"size_bytes":64*1024*1024}]}}

def expected(payload):
    vals=[(a+b)&15 for a,b in zip(payload["a"],payload["b"])]
    packed=bytes((vals[i]<<4)|(vals[i+1] if i+1<len(vals) else 0) for i in range(0,len(vals),2))
    return hashlib.sha256(packed).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--duration",type=int,default=7200)
    ap.add_argument("--workers",type=int,default=8)
    ap.add_argument("--batch",type=int,default=32)
    ap.add_argument("--seed",type=int,default=1)
    args=ap.parse_args()
    rng=random.Random(args.seed)
    root=Path(os.environ.get("RUNNER_TEMP",tempfile.gettempdir()))/"matrixflow-pool-soak"
    root.mkdir(parents=True,exist_ok=True)
    db=root/"pool.sqlite3"
    if db.exists(): db.unlink()
    pool=HardwarePool(db,active_capacity=4,standby_capacity=4,heartbeat_timeout=30,lease_seconds=20)
    workers=[WorkerRuntime(f"soak-{i:02d}") for i in range(args.workers)]
    for i,w in enumerate(workers):
        pool.register(w.worker_id,w.inventory,w.capabilities)
    roles={w.worker_id:pool.worker(w.worker_id)["role"] for w in workers}
    active=[w for w in workers if roles[w.worker_id]=="active"]
    stop=threading.Event()
    lock=threading.Lock()
    counts={"completed":0,"mismatches":0,"claims":0,"reopens":0,"errors":0}
    started=time.monotonic()
    deadline=started+args.duration
    batch_no=0
    def make_payload(seq):
        local=random.Random(args.seed*1000003+seq)
        n=4096
        a=[local.randrange(16) for _ in range(n)]
        b=[local.randrange(16) for _ in range(n)]
        return {"a":a,"b":b}
    def heartbeat_loop():
        while not stop.is_set():
            for w in workers:
                try:
                    pool.heartbeat(w.worker_id)
                except Exception as exc:
                    with lock: counts["errors"]+=1
                    print("HEARTBEAT_ERROR",w.worker_id,type(exc).__name__,str(exc)[:160],flush=True)
            stop.wait(5)
    def worker_loop(w):
        local_done=0
        while not stop.is_set():
            try:
                lease=pool.claim(w.worker_id)
                if lease is None:
                    time.sleep(.01); continue
                with lock: counts["claims"]+=1
                result=w.execute({"protocol_version":1,"task_id":lease["task_id"],
                                  "capability":lease["capability"],"payload":lease["payload"]})
                if result["status"]!="success":
                    pool.fail(w.worker_id,lease["task_id"],lease["lease_token"],result.get("error","failed"))
                    with lock: counts["errors"]+=1
                    continue
                if result["output"]["sha256"]!=expected(lease["payload"]):
                    with lock: counts["mismatches"]+=1
                    raise AssertionError("FP4 output digest mismatch")
                pool.complete(w.worker_id,lease["task_id"],lease["lease_token"],result)
                with lock: counts["completed"]+=1
                local_done+=1
            except Exception as exc:
                with lock: counts["errors"]+=1
                print("WORKER_ERROR",w.worker_id,type(exc).__name__,str(exc)[:240],flush=True)
                time.sleep(.05)
        return local_done
    with ThreadPoolExecutor(max_workers=len(active)+1) as executor:
        heartbeat_future=executor.submit(heartbeat_loop)
        futures=[executor.submit(worker_loop,w) for w in active]
        while time.monotonic()<deadline:
            batch_no+=1
            for j in range(args.batch):
                seq=batch_no*args.batch+j
                payload=make_payload(seq)
                pool.submit(f"task-{seq:09d}","fp4.vector_add",payload,max_attempts=3)
            # Keep the queue bounded: wait for this batch to finish before
            # submitting the next one, so the test measures sustained service
            # rather than creating an unbounded backlog.
            batch_deadline=time.monotonic()+90
            while time.monotonic()<batch_deadline:
                states=[pool.task(f"task-{batch_no*args.batch+j:09d}")["status"]
                        for j in range(args.batch)]
                if all(state=="completed" for state in states):
                    break
                time.sleep(.1)
            else:
                raise TimeoutError(f"batch {batch_no} did not drain within 90 seconds")
            if batch_no%20==0:
                # Reopen the same durable database through a fresh manager object.
                pool=HardwarePool(db,active_capacity=4,standby_capacity=4,
                                  heartbeat_timeout=30,lease_seconds=20)
                with lock: counts["reopens"]+=1
                snap=pool.snapshot()
                if snap["pool"]["active_online"]!=4 or snap["pool"]["standby_online"]!=4:
                    raise AssertionError("pool role counts changed during steady-state soak")
            if batch_no%10==0:
                elapsed=time.monotonic()-started
                print("SOAK_PROGRESS",json.dumps({"elapsed_s":round(elapsed,1),"batch":batch_no,
                      "submitted":batch_no*args.batch,**counts}),flush=True)
        # Drain all submitted work before stopping workers.
        drain_deadline=time.monotonic()+180
        while time.monotonic()<drain_deadline:
            snap=pool.snapshot()
            if snap["tasks"].get("queued",0)==0 and snap["tasks"].get("leased",0)==0:
                break
            time.sleep(.2)
        stop.set()
        for f in futures: f.result(timeout=10)
    snap=pool.snapshot()
    with sqlite3.connect(db) as con:
        integrity=con.execute("PRAGMA integrity_check").fetchone()[0]
        event_count=con.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        task_count=con.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
        completed_count=con.execute("SELECT COUNT(*) FROM tasks WHERE status='completed'").fetchone()[0]
    summary={"duration_s":round(time.monotonic()-started,1),"batches":batch_no,
      "submitted":batch_no*args.batch,**counts,"database_integrity":integrity,
      "database_tasks":task_count,"database_completed":completed_count,"audit_events":event_count,
      "task_states":snap["tasks"],"pool":snap["pool"]}
    print("MATRIXFLOW_POOL_SQLITE_SOAK_SUMMARY",json.dumps(summary,sort_keys=True),flush=True)
    if integrity!="ok" or counts["mismatches"] or counts["errors"] or task_count!=batch_no*args.batch or completed_count!=task_count:
        raise SystemExit("SOAK_QUALIFICATION_FAILED")
    print("MATRIXFLOW_POOL_SQLITE_SOAK_PASS",flush=True)

if __name__=="__main__": main()
