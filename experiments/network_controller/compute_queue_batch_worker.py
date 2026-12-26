#!/usr/bin/env python3
"""MatrixFlow durable queue worker: batched signed INT8 matrix-vector products."""
from __future__ import annotations
import argparse, ctypes, hashlib, json, os, struct, time
from agent import NetworkAgent
from protocol import decode_frame, encode_frame

TASK_TYPE="matrixflow.int8_matvec_batch.v1"
MAX_TASK_PAYLOAD_BYTES=131072
BATCH,ROWS,COLS=64,128,128

def make_payload(seed:int,batch:int=BATCH,rows:int=ROWS,cols:int=COLS)->bytes:
    matrix=bytes((((seed*19+r*7+c*11)%31)-15)&255 for r in range(rows) for c in range(cols))
    vectors=bytes((((seed*23+b*13+c*5)%31)-15)&255 for b in range(batch) for c in range(cols))
    value=struct.pack("!HHH",batch,rows,cols)+matrix+vectors
    if len(value)>MAX_TASK_PAYLOAD_BYTES: raise ValueError("batch payload too large")
    return value

def parse_payload(payload:bytes):
    if len(payload)<6: raise ValueError("short batch payload")
    batch,rows,cols=struct.unpack("!HHH",payload[:6])
    if not all(1<=x<=256 for x in (batch,rows,cols)): raise ValueError("invalid dimensions")
    expected=6+rows*cols+batch*cols
    if len(payload)!=expected: raise ValueError(f"payload size {len(payload)} != {expected}")
    return batch,rows,cols,payload[6:6+rows*cols],payload[6+rows*cols:]

def python_batch(payload:bytes)->bytes:
    batch,rows,cols,mraw,vraw=parse_payload(payload)
    matrix=[x if x<128 else x-256 for x in mraw]
    vectors=[x if x<128 else x-256 for x in vraw]
    out=[]
    for b in range(batch):
        v=vectors[b*cols:(b+1)*cols]
        for r in range(rows):
            off=r*cols
            out.append(sum(matrix[off+c]*v[c] for c in range(cols)))
    return struct.pack("!HH",batch,rows)+struct.pack(f"!{len(out)}q",*out)

def load_kernel(path):
    if not path: return None,None
    lib=ctypes.CDLL(path); fn=lib.mfrc_int8_matvec_batch_auto
    p8=ctypes.POINTER(ctypes.c_int8); p64=ctypes.POINTER(ctypes.c_int64)
    fn.argtypes=[p8,p8,ctypes.c_int32,ctypes.c_int32,ctypes.c_int32,p64]
    fn.restype=ctypes.c_int
    return fn,lib

def native_batch(payload,fn):
    batch,rows,cols,mraw,vraw=parse_payload(payload)
    m=(ctypes.c_int8*len(mraw)).from_buffer_copy(mraw)
    v=(ctypes.c_int8*len(vraw)).from_buffer_copy(vraw)
    n=batch*rows; out=(ctypes.c_int64*n)()
    status=fn(m,v,batch,rows,cols,out)
    if status: raise RuntimeError(f"native kernel status={status}")
    return struct.pack("!HH",batch,rows)+struct.pack(f"!{n}q",*out)

def self_test():
    payload=(struct.pack("!HHH",2,2,3)+bytes([1,2,3,4,5,6])+bytes([7,8,9,2,1,0]))
    expected=struct.pack("!HH",2,2)+struct.pack("!4q",50,122,4,13)
    assert python_batch(payload)==expected
    fn,lib=load_kernel(os.environ.get("MFRC_MATVEC_LIB"))
    if fn: assert native_batch(payload,fn)==expected
    p=make_payload(12)
    if fn: assert native_batch(p,fn)==python_batch(p)
    print("MFC_INT8_BATCH_SELF_TEST=PASS backend="+("native-c" if fn else "python"),flush=True)
    if lib is not None: assert fn is not None

def claim(client,queue):
    body=json.dumps({"queue_name":queue,"lease_seconds":180}).encode()
    status,raw=client.request("POST","/v1/tasks/claim",body)
    if status==204: return None
    if status!=200: client.parse_json(status,raw); raise RuntimeError(f"claim HTTP {status}")
    meta,payload=decode_frame(raw,MAX_TASK_PAYLOAD_BYTES)
    if meta.get("task_type")!=TASK_TYPE: raise RuntimeError("wrong task type")
    if meta.get("payload_sha256")!=hashlib.sha256(payload).hexdigest(): raise RuntimeError("input hash mismatch")
    return meta,payload

def finish(client,task,worker,result):
    body=json.dumps({"task_id":task["task_id"],"lease_token":task["lease_token"],"lease_seconds":180}).encode()
    status,raw=client.request("POST","/v1/tasks/heartbeat",body)
    if client.parse_json(status,raw).get("ok") is not True: raise RuntimeError("heartbeat rejected")
    frame=encode_frame({"task_id":task["task_id"],"lease_token":task["lease_token"],"worker_id":worker},result,MAX_TASK_PAYLOAD_BYTES)
    status,raw=client.request("POST","/v1/tasks/complete",frame,"application/vnd.matrixflow.frame")
    if client.parse_json(status,raw).get("ok") is not True: raise RuntimeError("completion rejected")

def run_worker(url,worker,token,queue,max_tasks,idle_timeout):
    fn,lib=load_kernel(os.environ.get("MFRC_MATVEC_LIB"))
    backend="native-c-batch" if fn else "python-batch"
    client=NetworkAgent(url,worker,token,timeout=60); count=0; start=time.monotonic(); last=start
    try:
        info=client.connect("matrixflow-"+worker+"-batch-worker")
        print(f"MFC_BATCH_WORKER=CONNECTED user={info.get('user_id')} backend={backend}",flush=True)
        while True:
            taskpair=claim(client,queue)
            if taskpair is None:
                if max_tasks and count>=max_tasks: break
                if time.monotonic()-last>=idle_timeout: break
                time.sleep(.5); continue
            task,payload=taskpair; t=time.monotonic()
            try:
                result=native_batch(payload,fn) if fn else python_batch(payload)
                finish(client,task,worker,result)
            except BaseException as exc:
                try:
                    body=json.dumps({"task_id":task["task_id"],"lease_token":task["lease_token"],"error":f"{type(exc).__name__}: {exc}"[:900],"retry_delay_seconds":.25}).encode()
                    status,raw=client.request("POST","/v1/tasks/fail",body); client.parse_json(status,raw)
                finally: raise
            count+=1; last=time.monotonic()
            batch,rows,cols,_,_=parse_payload(payload)
            print(f"MFC_BATCH_TASK_COMPLETE=PASS worker={worker} task={task['task_id']} vectors={batch} shape={rows}x{cols} macs={batch*rows*cols} input_bytes={len(payload)} output_bytes={len(result)} sha256={hashlib.sha256(result).hexdigest()} backend={backend} seconds={time.monotonic()-t:.6f}",flush=True)
            if max_tasks and count>=max_tasks: break
        if max_tasks and count!=max_tasks: raise TimeoutError(f"{worker} completed {count}/{max_tasks}")
        print(f"MFC_BATCH_WORKER_SUMMARY=PASS worker={worker} tasks={count} backend={backend} elapsed={time.monotonic()-start:.3f}",flush=True)
        return count
    finally: client.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url"); p.add_argument("--user-id"); p.add_argument("--queue-name")
    p.add_argument("--token-env",default="MFC_TOKEN"); p.add_argument("--max-tasks",type=int,default=0)
    p.add_argument("--idle-timeout",type=float,default=30); p.add_argument("--self-test",action="store_true")
    a=p.parse_args()
    if a.self_test: self_test(); return 0
    if not all((a.url,a.user_id,a.queue_name)): p.error("--url --user-id --queue-name required")
    token=os.environ.get(a.token_env,"")
    if len(token)<24: raise RuntimeError("OIDC token missing or too short")
    run_worker(a.url,a.user_id,token,a.queue_name,a.max_tasks,a.idle_timeout)
    return 0
if __name__=="__main__": raise SystemExit(main())
