#!/usr/bin/env python3
"""Submit 64 MatrixFlow batched INT8 MatVec tasks and verify every output."""
import argparse,hashlib,os,time
from agent import NetworkAgent
from protocol import decode_frame,encode_frame
from compute_queue_batch_worker import MAX_TASK_PAYLOAD_BYTES,TASK_TYPE,make_payload,python_batch,BATCH,ROWS,COLS

WORKERS=[f"worker-{i}" for i in range(8)]

def client_for(url,token):
    c=NetworkAgent(url,"control",token,timeout=90); info=c.connect("matrixflow-batch-admin")
    if info.get("user_id")!="control": c.close(); raise RuntimeError("admin identity mismatch")
    return c

def submit(c,task_id,queue,seed):
    payload=make_payload(seed)
    frame=encode_frame({"task_id":task_id,"queue_name":queue,"task_type":TASK_TYPE,"max_attempts":2},payload,MAX_TASK_PAYLOAD_BYTES)
    status,raw=c.request("POST","/v1/tasks",frame,"application/vnd.matrixflow.frame")
    data=c.parse_json(status,raw)
    if data.get("ok") is not True or data.get("queued") is not True: raise RuntimeError(f"enqueue failed {task_id}: {data}")
    print(f"MFC_BATCH_ENQUEUE=PASS task={task_id} queue={queue} vectors={BATCH} bytes={len(payload)} input_sha256={hashlib.sha256(payload).hexdigest()}",flush=True)

def stats(c):
    status,raw=c.request("GET","/v1/tasks/stats",None); return c.parse_json(status,raw)

def wait(c,total,timeout):
    deadline=time.monotonic()+timeout; last={}
    while time.monotonic()<deadline:
        last=stats(c)
        if last.get("failed",0): raise RuntimeError(f"queue task failed: {last}")
        if last.get("total")==total and last.get("succeeded")==total and last.get("queued")==0 and last.get("leased")==0:
            print(f"MFC_BATCH_QUEUE_DRAINED=PASS stats={last}",flush=True); return
        time.sleep(1)
    raise TimeoutError(f"queue not drained: {last}")

def verify(c,tasks):
    count=0
    for task_id,seed in tasks:
        status,raw=c.request("GET",f"/v1/tasks/result/{task_id}",None)
        if status!=200: c.parse_json(status,raw); raise RuntimeError(f"missing result {task_id}")
        meta,result=decode_frame(raw,MAX_TASK_PAYLOAD_BYTES)
        expected=python_batch(make_payload(seed))
        if result!=expected: raise RuntimeError(f"result mismatch {task_id}")
        if meta.get("result_sha256")!=hashlib.sha256(result).hexdigest(): raise RuntimeError(f"result hash mismatch {task_id}")
        count+=BATCH
    print(f"MFC_BATCH_RESULT_INTEGRITY=PASS tasks={len(tasks)} vectors={count} rows={ROWS} columns={COLS}",flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["self-test","phase1","verify1","phase2","verifyall"])
    p.add_argument("--url"); p.add_argument("--timeout",type=float,default=600)
    p.add_argument("--token-env",default="MFC_TOKEN"); a=p.parse_args()
    if a.phase=="self-test":
        assert len(python_batch(make_payload(7,batch=3,rows=5,cols=9)))==4+3*5*8
        print("MFC_BATCH_DEMO_SELF_TEST=PASS",flush=True); return
    token=os.environ.get(a.token_env,"")
    if not a.url or len(token)<24: p.error("--url and valid MFC_TOKEN required")
    c=client_for(a.url,token)
    try:
        if a.phase=="phase1":
            for i,w in enumerate(WORKERS): submit(c,f"batch-p1-{i:02d}",w,i)
        elif a.phase=="verify1":
            wait(c,8,a.timeout); verify(c,[(f"batch-p1-{i:02d}",i) for i in range(8)])
        elif a.phase=="phase2":
            for i in range(56): submit(c,f"batch-p2-{i:02d}","cpu",8+i)
        else:
            wait(c,64,a.timeout)
            tasks=[(f"batch-p1-{i:02d}",i) for i in range(8)]+[(f"batch-p2-{i:02d}",8+i) for i in range(56)]
            verify(c,tasks)
            print(f"MFC_EIGHT_CPU_BATCHED_MATVEC=PASS workers=8 tasks=64 vectors={64*BATCH} macs={64*BATCH*ROWS*COLS}",flush=True)
    finally: c.close()
if __name__=="__main__": main()
