#!/usr/bin/env python3
"""Eight-worker MatrixFlow pool protocol over the existing authenticated reverse-link fabric.

The controller owns the SQLite pool state. Each worker maintains one authenticated
MuxTunnel session and a single bounded control stream. No new public listener,
arbitrary shell, or worker-to-host port forwarding is introduced.
"""
from __future__ import annotations
import argparse, base64, hashlib, json, os, socket, struct, threading, time
from pathlib import Path

from pool_manager import HardwarePool
from github_state_store import GitHubBranchStore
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


def rpc_loop(sock, worker_id, manager, registered_event, lock, state_store=None):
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
                elif op=="state_put":
                    if state_store is None: raise RuntimeError("persistent state store is not configured")
                    raw=base64.b64decode(request.get("payload_b64",""),validate=True)
                    data=state_store.put(request.get("key"),raw)
                elif op=="state_get":
                    if state_store is None: raise RuntimeError("persistent state store is not configured")
                    raw=state_store.get(request.get("key"))
                    data={"key":request.get("key"),"payload_b64":base64.b64encode(raw).decode("ascii"),"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw)}
                elif op=="state_list":
                    if state_store is None: raise RuntimeError("persistent state store is not configured")
                    data={"keys":state_store.list(request.get("prefix",""))}
                elif op=="state_verify":
                    if state_store is None: raise RuntimeError("persistent state store is not configured")
                    data=state_store.verify(request.get("key"))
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
    def __init__(self,*args,manager,registered_event,registration_lock,state_store=None,**kwargs):
        self.pool_manager=manager
        self.state_store=state_store
        self.registered_event=registered_event
        self.registration_lock=registration_lock
        super().__init__(*args,**kwargs)

    def route_open(self,source,metadata):
        if metadata=={"kind":CONTROL_KIND}:
            if source not in self.workers:
                raise PermissionError("unauthorized pool control source")
            local,remote=socket.socketpair()
            threading.Thread(target=rpc_loop,
                args=(remote,source,self.pool_manager,self.registered_event,self.registration_lock,self.state_store),
                daemon=True).start()
            return local
        return super().route_open(source,metadata)


def rpc(sock, op, **fields):
    send_rpc(sock,{"op":op,**fields})
    response=recv_rpc(sock)
    if not response.get("ok"):
        raise RuntimeError(response.get("error","PoolError")+": "+response.get("message",""))
    return response.get("data")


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
    manager=HardwarePool(args.database,active_capacity=4,standby_capacity=4,
                         heartbeat_timeout=args.heartbeat_timeout,lease_seconds=args.lease_seconds)
    state_store=GitHubBranchStore(args.state_token or args.github_token,args.state_repository or args.repo,
        primary=args.state_primary_branch,mirror=args.state_mirror_branch)
    state_info=state_store.bootstrap()
    print("MATRIXFLOW_GITHUB_STATE_STORE_READY",json.dumps(state_info),flush=True)
    registered=threading.Event()
    registration_lock=threading.Lock()
    routes={worker:next(other for other in workers if other!=worker) for worker in workers}
    controller=PoolBridgeController(list(workers),args.repo,args.run_id,args.branch,args.head_sha,
        certfile=args.tls_cert,keyfile=args.tls_key,source_workers=list(workers),
        routes=routes,expected_reports=1,auth_validator=None,bind="127.0.0.1",port=args.port,
        manager=manager,registered_event=registered,registration_lock=registration_lock,state_store=state_store)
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
    raw=mux=control=None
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
        print("MATRIXFLOW_POOL_WORKER_REGISTERED",json.dumps({
            "worker_id":args.worker_id,"role":role,"architecture":runtime.inventory["cpu"]["architecture"],
            "logical_cpus":runtime.inventory["cpu"]["logical_cpus"]}),flush=True)
        if args.restore_config_prefix and record["generation"] == 1:
            if not args.restore_config_dir:
                raise ValueError("--restore-config-prefix requires --restore-config-dir")
            root=Path(args.restore_config_dir).resolve()
            root.mkdir(parents=True,exist_ok=True)
            restore_deadline=time.monotonic()+args.restore_wait_seconds
            while True:
                keys=rpc(control,"state_list",prefix=args.restore_config_prefix)["keys"]
                if keys and all(rpc(control,"state_verify",key=key).get("replicas_match") for key in keys):
                    break
                if time.monotonic()>=restore_deadline:
                    break
                time.sleep(2)
            if args.restore_required and not keys:
                raise TimeoutError("required configuration prefix did not appear before restore timeout")
            if args.restore_required and not all(rpc(control,"state_verify",key=key).get("replicas_match") for key in keys):
                raise TimeoutError("configuration was not fully replicated to both GitHub state branches")
            restored=0
            for key in keys:
                relative=key[len(args.restore_config_prefix):]
                if not relative or relative.startswith("/") or ".." in Path(relative).parts:
                    raise ValueError("unsafe restored configuration path")
                target=(root/relative).resolve()
                if root not in target.parents:
                    raise ValueError("restored configuration escaped target directory")
                target.parent.mkdir(parents=True,exist_ok=True)
                raw=rpc(control,"state_get",key=key)
                target.write_bytes(base64.b64decode(raw["payload_b64"],validate=True))
                restored+=1
            print("MATRIXFLOW_CONFIG_RESTORE_PASS",json.dumps({"prefix":args.restore_config_prefix,"files":restored,"directory":str(root)}),flush=True)
        if args.publish_config_dir and record["generation"] == 1:
            source=Path(args.publish_config_dir).resolve()
            if not source.is_dir():
                raise ValueError("--publish-config-dir must name an existing directory")
            published=0
            skipped=[]
            for item in sorted(source.rglob("*")):
                if not item.is_file() or item.is_symlink():
                    continue
                relative=item.relative_to(source).as_posix()
                lower=relative.lower()
                if any(part in (".git",".ssh","__pycache__") for part in Path(relative).parts) or lower.endswith((".pem",".key",".p12",".pfx")) or any(x in Path(relative).name.lower() for x in ("secret","token","credential")) or Path(relative).name.startswith(".env"):
                    skipped.append(relative)
                    continue
                raw=item.read_bytes()
                if len(raw)>40*1024:
                    raise ValueError("configuration file exceeds 40 KiB state-object limit: "+relative)
                key=args.config_prefix.rstrip("/")+"/"+relative
                result=rpc(control,"state_put",key=key,payload_b64=base64.b64encode(raw).decode("ascii"))
                if not result.get("protected"):
                    raise RuntimeError("configuration did not reach both state replicas: "+key)
                published+=1
            print("MATRIXFLOW_CONFIG_PUBLISH_PASS",json.dumps({"prefix":args.config_prefix,"files":published,"skipped_sensitive_names":skipped}),flush=True)
        if args.state_smoke_test and record["generation"] == 1:
            payload=json.dumps({"worker_id":args.worker_id,"generation":record["generation"],"purpose":"non-secret state-store qualification"},sort_keys=True).encode()
            saved=rpc(control,"state_put",key="qualification/state-network-smoke.json",payload_b64=base64.b64encode(payload).decode("ascii"))
            loaded=rpc(control,"state_get",key="qualification/state-network-smoke.json")
            if base64.b64decode(loaded["payload_b64"],validate=True)!=payload or not saved.get("protected"):
                raise AssertionError("remote GitHub state round-trip or two-replica acknowledgement failed")
            verified=rpc(control,"state_verify",key="qualification/state-network-smoke.json")
            if not verified.get("replicas_match"):
                raise AssertionError("GitHub state replicas diverged")
            print("MATRIXFLOW_STATE_NETWORK_PASS",json.dumps({"worker_id":args.worker_id,"generation":record["generation"],"sha256":loaded["sha256"],"replicas_match":True}),flush=True)
        deadline=time.monotonic()+args.duration
        last_heartbeat=0.0
        while time.monotonic()<deadline:
            try:
                now=time.monotonic()
                if now-last_heartbeat>=args.heartbeat_interval:
                    state=rpc(control,"heartbeat")
                    role=state["role"]
                    last_heartbeat=now
                if role=="active":
                    lease=rpc(control,"claim")
                    if lease:
                        payload=lease["payload"]
                        if args.enable_fault_injection and payload.get("test_drop_worker_id")==args.worker_id:
                            print("MATRIXFLOW_TEST_WORKER_DROPPED_AFTER_CLAIM",args.worker_id,flush=True)
                            return 0
                        task={"protocol_version":1,"task_id":lease["task_id"],
                              "capability":lease["capability"],"payload":payload}
                        result=runtime.execute(task)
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
        if control is not None:
            try: control.close()
            except OSError: pass
        if mux is not None: mux.close()
        elif raw is not None: raw.close()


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
    c.add_argument("--state-repository",default=os.getenv("MATRIXFLOW_STATE_REPOSITORY"))
    c.add_argument("--state-token",default=os.getenv("MATRIXFLOW_STATE_TOKEN"),help="optional token for a separate private state repository")
    c.add_argument("--state-primary-branch",default=os.getenv("MATRIXFLOW_STATE_PRIMARY_BRANCH","matrixflow-state-primary"))
    c.add_argument("--state-mirror-branch",default=os.getenv("MATRIXFLOW_STATE_MIRROR_BRANCH","matrixflow-state-mirror"))
    c.add_argument("--workers",default=",".join(DEFAULT_WORKERS))
    c.add_argument("--generation",type=int,default=1)
    c.add_argument("--phase",choices=("initial","takeover"),default="initial")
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
    w.add_argument("--state-smoke-test",action="store_true",help="round-trip a non-secret test object through the GitHub state service")
    w.add_argument("--restore-config-prefix",default=None,help="restore keys below this prefix, e.g. shared-config/")
    w.add_argument("--restore-config-dir",default=None,help="local destination directory for restored configuration")
    w.add_argument("--restore-required",action="store_true",help="fail if no fully replicated configuration is available")
    w.add_argument("--restore-wait-seconds",type=float,default=0.0,help="wait for a publisher to finish writing both replicas")
    w.add_argument("--publish-config-dir",default=None,help="publish non-secret files from this directory")
    w.add_argument("--config-prefix",default="shared-config/",help="GitHub state key prefix used when publishing")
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
