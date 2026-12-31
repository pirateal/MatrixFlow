#!/usr/bin/env python3
"""Remote MatrixFlow hardware-pool worker service over the existing reverse TCP fabric."""
from __future__ import annotations
import argparse, hashlib, json, os, socket, socketserver, struct, threading, time
from worker import WorkerRuntime
from reverse_tcp_bridge import BridgeController, connect_websocket_retry, find_rendezvous, publish_rendezvous, token_proof, send_frame, recv_frame
from secure_tls_stream import TLSByteStream, certificate_sha256
from tcp_mux import MuxTunnel
from virtual_port_map import VirtualPortRegistry

SERVICE="fp4-worker"  # Single allowlisted remote execution service; loopback only.
VPORT=19392  # Registered only in the controller virtual-port policy.
MAX_TASK_FRAME=65536  # Bounded control payload.
WORKERS=("pool-worker-a","pool-worker-b")

def recv_exact(sock,size):
    parts=[]
    while size:
        part=sock.recv(size)
        if not part: raise ConnectionError("worker service stream closed")
        parts.append(part); size-=len(part)
    return b"".join(parts)

def send_json_frame(sock,value):
    raw=json.dumps(value,separators=(",",":")).encode()
    if not raw or len(raw)>MAX_TASK_FRAME: raise ValueError("worker service frame exceeds 64 KiB")
    sock.sendall(struct.pack("!I",len(raw))+raw)

def recv_json_frame(sock):
    size=struct.unpack("!I",recv_exact(sock,4))[0]
    if size<2 or size>MAX_TASK_FRAME: raise ValueError("invalid worker service frame size")
    return json.loads(recv_exact(sock,size))

class TaskHandler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(20)
        task=recv_json_frame(self.request)
        send_json_frame(self.request,self.server.runtime.execute(task))

class WorkerService(socketserver.ThreadingTCPServer):
    allow_reuse_address=True
    daemon_threads=True
    def __init__(self,runtime):
        self.runtime=runtime
        super().__init__(("127.0.0.1",0),TaskHandler)

def service_connector(metadata,address):
    if metadata!={"kind":"service","service":SERVICE}:
        raise PermissionError("only the fp4-worker service is exposed")
    return socket.create_connection(address,timeout=10)

def make_task(seed):
    a=[(i*(seed+3))%16 for i in range(257)]
    b=[(i*(seed+11)+5)%16 for i in range(257)]
    return {"task_id":f"remote-fp4-{seed}","protocol_version":1,
            "capability":"fp4.vector_add","payload":{"a":a,"b":b}}

def verify_result(task,result):
    if result.get("status")!="success":
        raise AssertionError("remote worker rejected task: "+str(result.get("error")))
    a,b=task["payload"]["a"],task["payload"]["b"]
    values=[(x+y)&15 for x,y in zip(a,b)]
    packed=bytes((values[i]<<4)|(values[i+1] if i+1<len(values) else 0)
                 for i in range(0,len(values),2))
    digest=hashlib.sha256(packed).hexdigest()
    output=result["output"]
    if output.get("values")!=values or output.get("packed_hex")!=packed.hex():
        raise AssertionError("remote FP4 output mismatch")
    if output.get("sha256")!=digest: raise AssertionError("remote FP4 digest mismatch")
    return {"cells":len(values),"packed_bytes":len(packed),"sha256":digest}

def run_peer(url,token,repo,run_id,node_id,target_id,target_address,fingerprint,timeout=150):
    runtime=WorkerRuntime(node_id)
    service=WorkerService(runtime)
    threading.Thread(target=service.serve_forever,daemon=True).start()
    raw=mux=None
    try:
        if not isinstance(fingerprint,str) or len(fingerprint)!=64:
            raise ValueError("pinned controller TLS fingerprint is required")
        raw=connect_websocket_retry(url,timeout=min(timeout,120))
        stream=TLSByteStream(raw,expected_fingerprint=fingerprint)
        stream.settimeout(25)
        challenge=recv_frame(stream); nonce=challenge.get("nonce")
        if challenge.get("type")!="challenge" or not isinstance(nonce,str):
            raise PermissionError("invalid controller challenge")
        send_frame(stream,{"type":"hello","node_id":node_id,"repo":repo,
          "run_id":str(run_id),"github_token":token,
          "proof":token_proof(token,nonce,node_id,str(run_id))})
        welcome=recv_frame(stream)
        if welcome.get("type")!="welcome" or welcome.get("worker")!=node_id:
            raise PermissionError("controller did not authorize worker")
        stream.settimeout(None)
        mux=MuxTunnel(stream,on_open=lambda metadata:service_connector(metadata,service.server_address),
                      stream_id_start=2)
        seed=3 if node_id==WORKERS[0] else 7
        task=make_task(seed)
        peer=mux.open_stream({"kind":"vport","address":target_address,"port":VPORT},timeout=25)
        try:
            peer.settimeout(30)
            send_json_frame(peer,task)
            result=recv_json_frame(peer)
            proof=verify_result(task,result)
        finally:
            peer.close()
        report=mux.open_stream({"kind":"report","report_id":node_id+"-fp4-1",
          "result":"PASS","bytes":proof["packed_bytes"],"sha256":proof["sha256"]},timeout=15)
        report.close()
        print(json.dumps({"event":"REMOTE_FP4_TASK_PASS","worker":node_id,
          "executed_by":target_id,**proof}),flush=True)
        if not mux._closed.wait(timeout):
            raise TimeoutError("controller did not close worker session after reports")
        return {"worker":node_id,"target":target_id,"task_pass":True,**proof}
    finally:
        if mux is not None: mux.close()
        elif raw is not None: raw.close()
        service.shutdown(); service.server_close()

def run_controller(args):
    registry=VirtualPortRegistry(WORKERS,port_services={VPORT:SERVICE})
    routes={WORKERS[0]:WORKERS[1],WORKERS[1]:WORKERS[0]}
    controller=BridgeController(list(WORKERS),args.repo,args.run_id,args.branch,args.head_sha,
      certfile=args.tls_cert,keyfile=args.tls_key,source_workers=list(WORKERS),
      routes=routes,expected_reports=2,auth_validator=None,bind="127.0.0.1",
      port=args.port,virtual_ports=registry)
    controller.start()
    publish_rendezvous(args.public_url,args.github_token,args.repo,args.run_id,
      args.issue_number,list(WORKERS),args.timeout+60,args.branch,args.head_sha,
      tls_fingerprint=certificate_sha256(args.tls_cert))
    print("HARDWARE_POOL_CONTROLLER_READY",json.dumps(registry.snapshot()),flush=True)
    try:
        if not controller.ready.wait(args.timeout):
            raise TimeoutError("both remote hardware workers did not authenticate")
        print("BOTH_HARDWARE_POOL_WORKERS_AUTHENTICATED",flush=True)
        if not controller.result.wait(args.timeout):
            raise TimeoutError(f"received {len(controller.result_record)} of 2 FP4 task reports")
        time.sleep(1.5)
        if len(controller.result_record)!=2: raise AssertionError("expected two remote task reports")
        print("REMOTE_HARDWARE_POOL_FP4_BIDIRECTIONAL_PASS",
              json.dumps(controller.result_record,sort_keys=True),flush=True)
        return 0
    finally: controller.close()

def run_worker(args):
    record=find_rendezvous(args.github_token,args.repo,args.run_id,args.issue_number,
      args.timeout,require_tls=True,return_record=True)
    if set(record.get("workers",[]))!=set(WORKERS):
        raise PermissionError("rendezvous worker roster mismatch")
    target=WORKERS[1] if args.node_id==WORKERS[0] else WORKERS[0]
    address=VirtualPortRegistry(WORKERS,port_services={VPORT:SERVICE}).address_for(target)
    result=run_peer(record["url"],args.github_token,args.repo,args.run_id,args.node_id,
      target,address,record["tls_fingerprint"],timeout=args.timeout)
    print("HARDWARE_POOL_REMOTE_WORKER_COMPLETE",json.dumps(result),flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    c=sub.add_parser("controller")
    for name,default in (("github-token",os.getenv("GITHUB_TOKEN")),("repo",os.getenv("GITHUB_REPOSITORY")),
                         ("run-id",os.getenv("GITHUB_RUN_ID")),("branch",os.getenv("GITHUB_REF_NAME")),
                         ("head-sha",os.getenv("GITHUB_SHA"))):
        c.add_argument("--"+name,default=default)
    c.add_argument("--public-url",required=True); c.add_argument("--tls-cert",required=True)
    c.add_argument("--tls-key",required=True); c.add_argument("--issue-number",type=int,default=526)
    c.add_argument("--port",type=int,default=8765); c.add_argument("--timeout",type=int,default=180)
    w=sub.add_parser("worker"); w.add_argument("--node-id",choices=WORKERS,required=True)
    w.add_argument("--github-token",default=os.getenv("GITHUB_TOKEN"))
    w.add_argument("--repo",default=os.getenv("GITHUB_REPOSITORY"))
    w.add_argument("--run-id",default=os.getenv("GITHUB_RUN_ID"))
    w.add_argument("--issue-number",type=int,default=526); w.add_argument("--timeout",type=int,default=180)
    args=parser.parse_args()
    if not all((args.github_token,args.repo,args.run_id)): parser.error("GitHub token, repository and run ID are required")
    if args.mode=="controller":
        if not all((args.branch,args.head_sha)): parser.error("controller requires branch and head SHA")
        raise SystemExit(run_controller(args))
    run_worker(args)
if __name__=="__main__": main()
