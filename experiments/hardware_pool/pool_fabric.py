#!/usr/bin/env python3
"""Eight-worker MatrixFlow pool protocol over the existing authenticated reverse-link fabric.

The controller owns the SQLite pool state. Each worker maintains one authenticated
MuxTunnel session and a single bounded control stream. No new public listener,
arbitrary shell, or worker-to-host port forwarding is introduced.
"""
from __future__ import annotations
import argparse, hashlib, json, os, socket, struct, threading, time
from pathlib import Path

from pool_manager import HardwarePool
from worker import WorkerRuntime
from reverse_tcp_bridge import (
    BridgeController, connect_websocket_retry, find_rendezvous,
    publish_rendezvous, token_proof, send_frame, recv_frame,
)
from secure_tls_stream import TLSByteStream, certificate_sha256
from tcp_mux import MuxTunnel

CONTROL_KIND = "pool-control"
MAX_FRAME = 65536
DEFAULT_WORKERS = tuple(f"pool-worker-{i}" for i in range(1, 9))


def recv_exact(sock, size):
    chunks=[]
    while size:
        part=sock.recv(size)
        if not part: raise ConnectionError("pool control stream closed")
        chunks.append(part); size-=len(part)
    return b"".join(chunks)


def send_rpc(sock, value):
    raw=json.dumps(value,separators=(",",":"),sort_keys=True).encode()
    if not raw or len(raw)>MAX_FRAME: raise ValueError("pool RPC frame exceeds 64 KiB")
    sock.sendall(struct.pack("!I",len(raw))+raw)


def recv_rpc(sock):
    size=struct.unpack("!I",recv_exact(sock,4))[0]
    if size<2 or size>MAX_FRAME: raise ValueError("invalid pool RPC frame length")
    value=json.loads(recv_exact(sock,size))
    if not isinstance(value,dict): raise ValueError("pool RPC must be a JSON object")
    return value


def rpc_loop(sock, worker_id, manager, registered_event, lock):
    """Bind worker identity to the authenticated Mux source, never to caller input."""
    try:
        sock.settimeout(35)
        while True:
            request=recv_rpc(sock)
            op=request.get("op")
            try:
                if op=="register":
                    data=manager.register(worker_id,request.get("inventory"),request.get("capabilities"))
                    with lock:
                        registered_event.set() if len(manager.snapshot()["workers"]) >= manager.active_capacity+manager.standby_capacity else None
                elif op=="heartbeat":
                    data=manager.heartbeat(worker_id)
                elif op=="claim":
                    data=manager.claim(worker_id)
                elif op=="complete":
                    data=manager.complete(worker_id,request.get("task_id"),request.get("lease_token"),request.get("result"))
                elif op=="fail":
                    data=manager.fail(worker_id,request.get("task_id"),request.get("lease_token"),request.get("error","worker failure"))
                else:
                    raise PermissionError("unsupported pool operation")
                send_rpc(sock,{"ok":True,"data":data})
            except Exception as exc:
                send_rpc(sock,{"ok":False,"error":type(exc).__name__,"message":str(exc)[:512]})
    except (ConnectionError, OSError, ValueError):
        pass
    finally:
        try: sock.close()
        except OSError: pass


class PoolBridgeController(BridgeController):
    def __init__(self,*args,manager,registered_event,registration_lock,**kwargs):
        self.pool_manager=manager
        self.registered_event=registered_event
        self.registration_lock=registration_lock
        super().__init__(*args,incremental_welcome=True,**kwargs)

    def route_open(self,source,metadata):
        if metadata=={"kind":CONTROL_KIND}:
            if source not in self.workers:
                raise PermissionError("unauthorized pool control source")
            if metadata not in ({"kind":CONTROL_KIND},{"kind":"pool-heartbeat"}):
                raise PermissionError("unsupported pool stream kind")
            local,remote=socket.socketpair()
            threading.Thread(target=rpc_loop,
                args=(remote,source,self.pool_manager,self.registered_event,self.registration_lock),
                daemon=True).start()
            return local
        return super().route_open(source,metadata)


def rpc(sock, op, **fields):
    send_rpc(sock,{"op":op,**fields})
    response=recv_rpc(sock)
    if not response.get("ok"):
        raise RuntimeError(response.get("error","PoolError")+": "+response.get("message",""))
    return response.get("data")


def heartbeat_pump(sock, interval, stop_event, role_state, role_lock, errors, rpc_fn=rpc):
    """Keep worker liveness independent from synchronous task execution."""
    while not stop_event.wait(interval):
        try:
            state=rpc_fn(sock,"heartbeat")
            with role_lock:
                role_state["role"]=state["role"]
                role_state["last_seen_monotonic"]=time.monotonic()
        except Exception as exc:
            errors.append(exc)
            stop_event.set()
            return


def task_vectors(seed):
    a=[(i*(seed+3))%16 for i in range(257)]
    b=[(i*(seed+11)+5)%16 for i in range(257)]
    values=[(x+y)&15 for x,y in zip(a,b)]
    packed=bytes((values[i]<<4)|(values[i+1] if i+1<len(values) else 0)
                 for i in range(0,len(values),2))
    return {"a":a,"b":b,"expected_sha256":hashlib.sha256(packed).hexdigest()}


def run_controller(args):
    workers=tuple(x.strip() for x in args.workers.split(",") if x.strip())
    if len(workers)!=8 or len(set(workers))!=8:
        raise ValueError("the qualification requires exactly eight unique worker IDs")
    # The strict AI qualification fills x86 active slots first regardless
    # of runner arrival order; the manager still promotes ARM standby nodes
    # after an actual x86 failure. Other pool phases remain architecture-neutral.
    manager=HardwarePool(args.database,active_capacity=4,standby_capacity=4,
                         heartbeat_timeout=args.heartbeat_timeout,lease_seconds=args.lease_seconds,
                         preferred_active_architecture=("x86_64" if args.phase=="ai-chat" else None))
    registered=threading.Event()
    registration_lock=threading.Lock()
    routes={worker:next(other for other in workers if other!=worker) for worker in workers}
    controller=PoolBridgeController(list(workers),args.repo,args.run_id,args.branch,args.head_sha,
        certfile=args.tls_cert,keyfile=args.tls_key,source_workers=list(workers),
        routes=routes,expected_reports=1,auth_validator=None,bind="127.0.0.1",port=args.port,
        manager=manager,registered_event=registered,registration_lock=registration_lock)
    controller.start()
    publish_rendezvous(args.public_url,args.github_token,args.repo,args.run_id,args.issue_number,
        list(workers),args.timeout+90,args.branch,args.head_sha,
        tls_fingerprint=certificate_sha256(args.tls_cert),generation=args.generation)
    print("MATRIXFLOW_EIGHT_WORKER_CONTROLLER_READY",json.dumps({
        "workers":workers,"active_capacity":4,"standby_capacity":4,
        "heartbeat_timeout":args.heartbeat_timeout,"lease_seconds":args.lease_seconds}),flush=True)
    try:
        if args.phase=="takeover":
            if not controller.ready.wait(args.timeout):
                raise TimeoutError("workers did not reconnect to replacement controller")
            deadline=time.monotonic()+args.timeout
            while time.monotonic()<deadline:
                state=manager.snapshot()
                if len(state["workers"])==8 and state["pool"]["active_online"]==4 and state["pool"]["standby_online"]==4:
                    break
                time.sleep(.25)
            else:
                raise TimeoutError("replacement controller did not restore the 4+4 pool")
            for index in range(1,5):
                task=manager.task(f"pool-fp4-{index}")
                expected=task["payload"]["expected_sha256"]
                actual=(task["result"] or {}).get("output",{}).get("sha256")
                if task["status"]!="completed" or actual!=expected:
                    raise AssertionError(f"persisted task pool-fp4-{index} is missing or changed")
            payload=task_vectors(97)
            manager.submit("pool-fp4-after-controller-takeover","fp4.vector_add",payload,max_attempts=3)
            deadline=time.monotonic()+args.failover_timeout
            while time.monotonic()<deadline:
                task=manager.task("pool-fp4-after-controller-takeover")
                if task["status"]=="completed": break
                time.sleep(.3)
            else:
                raise TimeoutError("pool did not execute new FP4 work after controller takeover")
            actual=manager.task("pool-fp4-after-controller-takeover")
            if actual["result"]["output"]["sha256"]!=payload["expected_sha256"]:
                raise AssertionError("post-takeover FP4 result digest mismatch")
            print("MATRIXFLOW_CONTROLLER_TAKEOVER_PASS",json.dumps({
                "generation":args.generation,"pool":manager.snapshot()["pool"],
                "persisted_tasks":[f"pool-fp4-{i}" for i in range(1,5)],
                "new_task":{"task_id":actual["task_id"],"attempts":actual["attempts"],
                            "worker_id":actual["worker_id"],"sha256":actual["result"]["output"]["sha256"]}},
                sort_keys=True),flush=True)
            return 0
        if not controller.ready.wait(args.timeout):
            raise TimeoutError("eight authenticated workers did not connect")
        deadline=time.monotonic()+args.timeout
        while time.monotonic()<deadline:
            snap=manager.snapshot()
            if len(snap["workers"])==8 and snap["pool"]["active_online"]==4 and snap["pool"]["standby_online"]==4:
                break
            time.sleep(.25)
        else:
            raise TimeoutError("all eight workers did not register into active/standby slots")
        snap=manager.snapshot()
        active=sorted(w["worker_id"] for w in snap["workers"] if w["role"]=="active" and w["status"]=="online")
        if len(active)!=4: raise AssertionError("expected exactly four online active workers")
        if args.phase=="ai-chat":
            by_id={worker["worker_id"]:worker for worker in snap["workers"]}
            missing=[wid for wid in workers if "ai.chat" not in by_id[wid]["capabilities"]]
            if missing:
                raise RuntimeError("AI inference capability missing on workers: "+", ".join(missing))
            active_arches={by_id[w["worker_id"]]["architecture"] for w in snap["workers"]
                           if w["role"]=="active" and w["status"]=="online"}
            standby_arches={by_id[w["worker_id"]]["architecture"] for w in snap["workers"]
                            if w["role"]=="standby" and w["status"]=="online"}
            if active_arches!={"x86_64"} or standby_arches!={"aarch64"}:
                raise RuntimeError("qualification requires four x86_64 active workers and four aarch64 standby workers; "
                    f"active={sorted(active_arches)} standby={sorted(standby_arches)}")
            model_digests={str(by_id[wid]["inventory"].get("ai_inference",{}).get("model_digest") or "")
                           for wid in workers}
            if len(model_digests)!=1 or "" in model_digests:
                raise RuntimeError("AI workers do not have one identical, verified Ollama model digest")
            common_model_digest=next(iter(model_digests))
            bad_fp4=[wid for wid in workers
                     if by_id[wid]["inventory"].get("fp4_logic",{}).get("engine")!="c-lut2-bitsliced64"]
            if bad_fp4:
                raise RuntimeError("compiled MatrixFlow FP4 kernel unavailable on workers: "+", ".join(bad_fp4))
            drop_worker=active[0]
            marker="MATRIXFLOW_AI_READY"
            ai_payload={
                "system":"You are a MatrixFlow worker. Follow the user's instruction exactly and do not use tools.",
                "prompt":"Reply with exactly this token and no other text: "+marker,
                "max_tokens":48,
            }
            manager.submit("pool-ai-chat-failover","ai.chat",ai_payload,
                requirements={"initial_worker_id":drop_worker,
                    "recovery_only_promoted":True,"test_drop_worker_id":drop_worker},
                max_attempts=3)
            deadline=time.monotonic()+args.failover_timeout
            while time.monotonic()<deadline:
                task=manager.task("pool-ai-chat-failover")
                if task["status"] in ("completed","failed"):
                    break
                time.sleep(.4)
            ai_task=manager.task("pool-ai-chat-failover")
            if ai_task["status"]!="completed":
                raise TimeoutError("AI chat task did not complete after promoted-standby recovery: "+str(ai_task["error"]))
            promoted=[w for w in manager.snapshot()["workers"]
                      if w["role"]=="active" and w["promoted_at"] is not None]
            promoted_ids={w["worker_id"] for w in promoted}
            if ai_task["attempts"]<2 or ai_task["worker_id"] not in promoted_ids:
                raise AssertionError("AI chat task was not recovered by a promoted standby")
            recovered_arch=by_id[ai_task["worker_id"]]["architecture"]
            if recovered_arch!="aarch64":
                raise AssertionError("AI chat task was not recovered by an ARM64 standby; got "+recovered_arch)
            ai_output=ai_task["result"]["output"]
            response=ai_output.get("response","")
            if marker not in response:
                raise AssertionError("AI model did not return the required verifier token: "+response[:500])

            fp4_arm_payload=task_vectors(211)
            fp4_x86_payload=task_vectors(223)
            manager.submit("pool-fp4-arm-after-ai-recovery","fp4.vector_add",fp4_arm_payload,
                requirements={"architecture":"aarch64"},max_attempts=3)
            manager.submit("pool-fp4-x86-after-ai-recovery","fp4.vector_add",fp4_x86_payload,
                requirements={"architecture":"x86_64"},max_attempts=3)
            deadline=time.monotonic()+args.failover_timeout
            while time.monotonic()<deadline:
                fp4_arm_task=manager.task("pool-fp4-arm-after-ai-recovery")
                fp4_x86_task=manager.task("pool-fp4-x86-after-ai-recovery")
                if all(t["status"] in ("completed","failed") for t in (fp4_arm_task,fp4_x86_task)):
                    break
                time.sleep(.3)
            fp4_arm_task=manager.task("pool-fp4-arm-after-ai-recovery")
            fp4_x86_task=manager.task("pool-fp4-x86-after-ai-recovery")
            for task,payload,expected_arch in (
                (fp4_arm_task,fp4_arm_payload,"aarch64"),
                (fp4_x86_task,fp4_x86_payload,"x86_64"),
            ):
                if task["status"]!="completed" or task["result"]["output"]["sha256"]!=payload["expected_sha256"]:
                    raise AssertionError(f"FP4 logic task failed on {expected_arch}: {task['error']}")
                if task["result"]["output"].get("engine")!="c-lut2-bitsliced64":
                    raise AssertionError(f"FP4 task on {expected_arch} did not use the compiled 64-lane LUT2 kernel")
                if by_id[task["worker_id"]]["architecture"]!=expected_arch:
                    raise AssertionError(f"FP4 task expected {expected_arch}, executed by {by_id[task['worker_id']]['architecture']}")

            fp4_arm_output=fp4_arm_task["result"]["output"]
            fp4_x86_output=fp4_x86_task["result"]["output"]
            final=manager.snapshot()
            print("MATRIXFLOW_AI_COMPUTE_POOL_PASS",json.dumps({
                "pool":final["pool"],
                "ai_task":{"task_id":ai_task["task_id"],"attempts":ai_task["attempts"],
                    "initial_worker":drop_worker,"executed_by":ai_task["worker_id"],
                    "initial_worker_architecture":by_id[drop_worker]["architecture"],
                    "recovered_architecture":recovered_arch,
                    "model":ai_output.get("model"),"model_digest":common_model_digest,
                    "generated_tokens":ai_output.get("generated_tokens"),
                    "tokens_per_second":ai_output.get("tokens_per_second"),
                    "response_sha256":ai_output.get("response_sha256"),
                    "verifier_token":marker},
                "fp4_arm_task":{"task_id":fp4_arm_task["task_id"],"executed_by":fp4_arm_task["worker_id"],
                    "architecture":by_id[fp4_arm_task["worker_id"]]["architecture"],
                    "cells":fp4_arm_output["cells"],"engine":fp4_arm_output["engine"],
                    "sha256":fp4_arm_output["sha256"]},
                "fp4_x86_task":{"task_id":fp4_x86_task["task_id"],"executed_by":fp4_x86_task["worker_id"],
                    "architecture":by_id[fp4_x86_task["worker_id"]]["architecture"],
                    "cells":fp4_x86_output["cells"],"engine":fp4_x86_output["engine"],
                    "sha256":fp4_x86_output["sha256"]},
                "dropped_worker":drop_worker,
                "promoted_workers":[w["worker_id"] for w in promoted]},
                sort_keys=True),flush=True)
            return 0

        drop_worker=active[0]
        task_ids=[]
        for index,worker_id in enumerate(active):
            task_id=f"pool-fp4-{index+1}"
            payload=task_vectors(index+11)
            if worker_id==drop_worker: payload["test_drop_worker_id"]=drop_worker
            manager.submit(task_id,"fp4.vector_add",payload,
                requirements={"initial_worker_id":worker_id,"recovery_only_promoted":worker_id==drop_worker},max_attempts=3)
            task_ids.append(task_id)
        print("MATRIXFLOW_POOL_TASKS_SUBMITTED",json.dumps({
            "active_workers":active,"standby_workers":sorted(w["worker_id"] for w in snap["workers"] if w["role"]=="standby"),
            "fault_injection_worker":drop_worker,"task_ids":task_ids}),flush=True)

        deadline=time.monotonic()+args.failover_timeout
        while time.monotonic()<deadline:
            state=manager.snapshot()
            tasks=[manager.task(task_id) for task_id in task_ids]
            if all(task["status"]=="completed" for task in tasks):
                break
            time.sleep(.4)
        else:
            raise TimeoutError("not all four FP4 tasks completed after standby failover")

        final=manager.snapshot()
        results=[manager.task(task_id) for task_id in task_ids]
        for task in results:
            expected=task["payload"]["expected_sha256"]
            actual=(task["result"] or {}).get("output",{}).get("sha256")
            if actual!=expected:
                raise AssertionError(f"{task['task_id']} digest mismatch: {actual} != {expected}")
        failed_task=next(t for t in results if t["payload"].get("test_drop_worker_id"))
        promoted=[w for w in final["workers"] if w["role"]=="active" and w["promoted_at"] is not None]
        promoted_ids={w["worker_id"] for w in promoted}
        if not promoted: raise AssertionError("no warm standby worker was promoted")
        if failed_task["attempts"]<2 or failed_task["worker_id"] not in promoted_ids:
            raise AssertionError("abandoned task was not recovered by a promoted standby worker")
        original=manager.worker(drop_worker)
        if original["status"]!="offline": raise AssertionError("fault-injected worker did not become offline")
        print("MATRIXFLOW_EIGHT_WORKER_FAILOVER_PASS",json.dumps({
            "pool":final["pool"],"workers":[{"worker_id":w["worker_id"],"role":w["role"],"status":w["status"]} for w in final["workers"]],
            "tasks":[{"task_id":t["task_id"],"attempts":t["attempts"],"executed_by":t["worker_id"],
                      "sha256":t["result"]["output"]["sha256"]} for t in results],
            "dropped_worker":drop_worker,"promoted_workers":[w["worker_id"] for w in promoted]},sort_keys=True),flush=True)
        return 0
    finally:
        controller.close()
        if args.checkpoint:
            with manager._connect() as db:
                db.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def run_worker_session(args, record):
    runtime=WorkerRuntime(args.worker_id)
    expected=set(x.strip() for x in args.workers.split(",") if x.strip())
    if set(record.get("workers",[]))!=expected or args.worker_id not in expected:
        raise PermissionError("pool rendezvous roster mismatch")
    raw=mux=control=heartbeat_control=None
    heartbeat_stop=None
    heartbeat_thread=None
    heartbeat_errors=[]
    role_state={}
    role_lock=threading.Lock()
    try:
        raw=connect_websocket_retry(record["url"],timeout=min(args.timeout,120))
        stream=TLSByteStream(raw,expected_fingerprint=record["tls_fingerprint"])
        stream.settimeout(25)
        challenge=recv_frame(stream)
        nonce=challenge.get("nonce")
        if challenge.get("type")!="challenge" or not isinstance(nonce,str):
            raise PermissionError("invalid controller challenge")
        send_frame(stream,{"type":"hello","node_id":args.worker_id,"repo":args.repo,
            "run_id":str(args.run_id),"github_token":args.github_token,
            "proof":token_proof(args.github_token,nonce,args.worker_id,str(args.run_id))})
        welcome=recv_frame(stream)
        if welcome.get("type")!="welcome" or welcome.get("worker")!=args.worker_id:
            raise PermissionError("controller did not authorize this worker")
        stream.settimeout(None)
        mux=MuxTunnel(stream,on_open=lambda metadata: (_ for _ in ()).throw(
            PermissionError("worker accepts no inbound service streams")),stream_id_start=2)
        control=mux.open_stream({"kind":CONTROL_KIND},timeout=25)
        role=rpc(control,"register",inventory=runtime.inventory,capabilities=runtime.capabilities)["role"]
        role_state["role"]=role
        heartbeat_control=mux.open_stream({"kind":"pool-heartbeat"},timeout=25)
        heartbeat_stop=threading.Event()
        heartbeat_thread=threading.Thread(target=heartbeat_pump,
            args=(heartbeat_control,args.heartbeat_interval,heartbeat_stop,
                  role_state,role_lock,heartbeat_errors),daemon=True,
            name="matrixflow-worker-heartbeat")
        heartbeat_thread.start()
        print("MATRIXFLOW_POOL_WORKER_REGISTERED",json.dumps({
            "worker_id":args.worker_id,"role":role,"architecture":runtime.inventory["cpu"]["architecture"],
            "logical_cpus":runtime.inventory["cpu"]["logical_cpus"],
            "capabilities":runtime.capabilities,
            "ai_model":runtime.inventory.get("ai_inference",{}).get("model"),
            "ai_model_digest":runtime.inventory.get("ai_inference",{}).get("model_digest"),
            "ai_available":runtime.inventory.get("ai_inference",{}).get("available",False)},sort_keys=True),flush=True)
        deadline=time.monotonic()+args.duration
        while time.monotonic()<deadline:
            try:
                if heartbeat_errors:
                    raise RuntimeError("independent worker heartbeat failed") from heartbeat_errors[0]
                with role_lock:
                    role=role_state["role"]
                if role=="active":
                    lease=rpc(control,"claim")
                    if lease:
                        payload=lease["payload"]
                        if args.enable_fault_injection and (payload.get("test_drop_worker_id")==args.worker_id or
                           lease.get("requirements",{}).get("test_drop_worker_id")==args.worker_id):
                            print("MATRIXFLOW_TEST_WORKER_DROPPED_AFTER_CLAIM",args.worker_id,flush=True)
                            return 0
                        task={"protocol_version":1,"task_id":lease["task_id"],
                              "capability":lease["capability"],"payload":payload}
                        result=runtime.execute(task)
                        if heartbeat_errors:
                            raise RuntimeError("worker heartbeat lost during task execution") from heartbeat_errors[0]
                        if result["status"]=="success":
                            rpc(control,"complete",task_id=lease["task_id"],
                                lease_token=lease["lease_token"],result=result)
                        else:
                            rpc(control,"fail",task_id=lease["task_id"],
                                lease_token=lease["lease_token"],error=result.get("error","execution failed"))
                        print("MATRIXFLOW_POOL_TASK_RESULT",json.dumps({
                            "worker_id":args.worker_id,"task_id":lease["task_id"],
                            "status":result["status"],"sha256":result.get("output",{}).get("sha256")}),flush=True)
                time.sleep(args.poll_interval)
            except (BrokenPipeError, ConnectionError, OSError):
                # Controller shutdown closes the control stream before the
                # outer MuxTunnel reader sets its closed event.
                if mux._closed.wait(5):
                    break
                raise
        if not mux._closed.wait(args.shutdown_wait):
            raise TimeoutError("controller did not close the pool session")
    finally:
        if heartbeat_stop is not None:
            heartbeat_stop.set()
        if heartbeat_control is not None:
            try: heartbeat_control.close()
            except OSError: pass
        if heartbeat_thread is not None:
            heartbeat_thread.join(timeout=3)
        if control is not None:
            try: control.close()
            except OSError: pass
        if mux is not None:
            # The fault-injection path deliberately abandons a lease. Close
            # the reverse link with the existing SHUTDOWN/ACK protocol and
            # join its reader, heartbeat and stream-pump threads before exit.
            mux.close(graceful=True, shutdown_timeout=2.0)
        elif raw is not None:
            raw.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="mode",required=True)
    c=sub.add_parser("controller")
    c.add_argument("--github-token",default=os.getenv("GITHUB_TOKEN"))
    c.add_argument("--repo",default=os.getenv("GITHUB_REPOSITORY"))
    c.add_argument("--run-id",default=os.getenv("GITHUB_RUN_ID"))
    c.add_argument("--branch",default=os.getenv("GITHUB_REF_NAME"))
    c.add_argument("--head-sha",default=os.getenv("GITHUB_SHA"))
    c.add_argument("--public-url",required=True); c.add_argument("--tls-cert",required=True)
    c.add_argument("--tls-key",required=True); c.add_argument("--issue-number",type=int,default=526)
    c.add_argument("--port",type=int,default=8765); c.add_argument("--timeout",type=int,default=240)
    c.add_argument("--failover-timeout",type=int,default=100)
    c.add_argument("--heartbeat-timeout",type=float,default=12)
    c.add_argument("--lease-seconds",type=float,default=30)
    c.add_argument("--database",default=os.getenv("MATRIXFLOW_POOL_DB","matrixflow-pool.sqlite3"))
    c.add_argument("--workers",default=",".join(DEFAULT_WORKERS))
    c.add_argument("--generation",type=int,default=1)
    c.add_argument("--phase",choices=("initial","takeover","ai-chat"),default="initial")
    c.add_argument("--checkpoint",action="store_true")
    w=sub.add_parser("worker")
    w.add_argument("--worker-id",choices=DEFAULT_WORKERS,required=True)
    w.add_argument("--github-token",default=os.getenv("GITHUB_TOKEN"))
    w.add_argument("--repo",default=os.getenv("GITHUB_REPOSITORY"))
    w.add_argument("--run-id",default=os.getenv("GITHUB_RUN_ID"))
    w.add_argument("--issue-number",type=int,default=526)
    w.add_argument("--workers",default=",".join(DEFAULT_WORKERS))
    w.add_argument("--timeout",type=int,default=240); w.add_argument("--duration",type=int,default=220)
    w.add_argument("--heartbeat-interval",type=float,default=2)
    w.add_argument("--poll-interval",type=float,default=.35)
    w.add_argument("--shutdown-wait",type=int,default=120)
    w.add_argument("--max-generations",type=int,default=1)
    w.add_argument("--reconnect-poll",type=float,default=4)
    w.add_argument("--enable-fault-injection",action="store_true")
    args=parser.parse_args()
    if not all((args.github_token,args.repo,args.run_id)):
        parser.error("GitHub token, repository and run ID are required")
    if args.mode=="controller":
        if not all((args.branch,args.head_sha)): parser.error("controller requires branch and head SHA")
        raise SystemExit(run_controller(args))
    last_generation=0
    completed=0
    deadline=time.monotonic()+args.duration
    while completed<args.max_generations and time.monotonic()<deadline:
        try:
            record=find_rendezvous(args.github_token,args.repo,args.run_id,args.issue_number,
                min(args.timeout,45),require_tls=True,return_record=True,require_generation=True)
            generation=record["generation"]
            if generation<=last_generation:
                time.sleep(args.reconnect_poll)
                continue
            run_worker_session(args,record)
            last_generation=generation
            completed+=1
        except TimeoutError:
            time.sleep(args.reconnect_poll)
    if completed<args.max_generations:
        raise TimeoutError(f"worker completed {completed} of {args.max_generations} controller generations")

if __name__=="__main__": main()
