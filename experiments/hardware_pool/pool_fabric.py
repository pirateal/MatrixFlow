#!/usr/bin/env python3
"""Eight-worker MatrixFlow pool protocol over the existing authenticated reverse-link fabric.

The controller owns the SQLite pool state. Each worker maintains one authenticated
MuxTunnel session and a single bounded control stream. No new public listener,
arbitrary shell, or worker-to-host port forwarding is introduced.
"""
from __future__ import annotations
import argparse, hashlib, json, os, socket, struct, sys, tempfile, threading, time
from pathlib import Path

_STORAGE_PATH = str(Path(__file__).resolve().parents[1] / "distributed_storage")
_HYPERCLOUD_PATH = str(Path(__file__).resolve().parents[1] / "hypercloud")
for _import_path in (_STORAGE_PATH, _HYPERCLOUD_PATH):
    if _import_path not in sys.path:
        sys.path.insert(0, _import_path)

from pool_manager import HardwarePool
from worker import WorkerRuntime
from distributed_compute_campaign import run_campaign
from reverse_tcp_bridge import (
    BridgeController, connect_websocket_retry, find_rendezvous,
    publish_rendezvous, token_proof, send_frame, recv_frame,
)
from secure_tls_stream import TLSByteStream, certificate_sha256
from tcp_mux import MuxTunnel
from storage_service import (
    STORAGE_OPEN, DistributedStorageVolume, StorageClient, StorageNode,
)
from blob_store import BlobStore
from vm_control import VmCommandQueue
from vm_checkpoint_replication import VmCheckpointReplicator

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


def rpc_loop(sock, worker_id, manager, registered_event, lock, vm_queue=None):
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
                elif op=="vm_claim" and vm_queue is not None:
                    authenticated_worker=manager.worker(worker_id)
                    data=vm_queue.claim(worker_id,authenticated_worker["architecture"])
                elif op=="vm_complete" and vm_queue is not None:
                    data=vm_queue.finish(request.get("command_id"),worker_id,
                        request.get("lease_token"),request.get("result"))
                elif op=="vm_fail" and vm_queue is not None:
                    data=vm_queue.fail(request.get("command_id"),worker_id,
                        request.get("lease_token"),request.get("error","VM command failed"))
                elif op=="vm_heartbeat" and vm_queue is not None:
                    data=vm_queue.report_worker_state(worker_id,request.get("instances"))
                elif op=="vm_lease_acquire" and vm_queue is not None:
                    manager.worker(worker_id)
                    data=vm_queue.acquire_execution_lease(worker_id,request.get("ttl_seconds",10))
                elif op=="vm_lease_renew" and vm_queue is not None:
                    manager.worker(worker_id)
                    data=vm_queue.renew_execution_lease(worker_id,request.get("epoch"),
                        request.get("lease_id"),request.get("ttl_seconds",10))
                elif op=="vm_lease_revoke" and vm_queue is not None:
                    manager.worker(worker_id)
                    data=vm_queue.revoke_execution_lease(worker_id,request.get("epoch"),
                        request.get("lease_id"))
                elif op=="vm_reconcile_poll" and vm_queue is not None:
                    data=vm_queue.uncertain_for_worker(worker_id)
                elif op=="vm_reconcile_result" and vm_queue is not None:
                    data=vm_queue.resolve_uncertain(request.get("command_id"),worker_id,request.get("evidence"))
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
    def __init__(self,*args,manager,registered_event,registration_lock,vm_queue=None,**kwargs):
        self.pool_manager=manager
        self.registered_event=registered_event
        self.registration_lock=registration_lock
        self.vm_queue=vm_queue
        super().__init__(*args,**kwargs)

    def route_open(self,source,metadata):
        if metadata=={"kind":CONTROL_KIND}:
            if source not in self.workers:
                raise PermissionError("unauthorized pool control source")
            local,remote=socket.socketpair()
            threading.Thread(target=rpc_loop,
                args=(remote,source,self.pool_manager,self.registered_event,self.registration_lock,self.vm_queue),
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


def qualify_swarm_storage(controller, manager, args):
    """Exercise controller-to-worker storage, replica ACKs and standby recovery."""
    snapshot = manager.snapshot()
    online = [w["worker_id"] for w in snapshot["workers"] if w["status"] == "online"]
    active = [w["worker_id"] for w in snapshot["workers"]
              if w["status"] == "online" and w["role"] == "active"]
    standby = [w["worker_id"] for w in snapshot["workers"]
               if w["status"] == "online" and w["role"] == "standby"]
    if len(online) < 3 or not active or len(standby) < 2:
        raise RuntimeError("swarm storage qualification requires one active and two standby nodes")

    clients = {}
    for worker_id in online:
        mux = controller.muxes.get(worker_id)
        if mux is None or mux._closed.is_set():
            raise ConnectionError(f"storage worker {worker_id} has no live MuxTunnel")
        clients[worker_id] = StorageClient(
            worker_id,
            lambda mux=mux: mux.open_stream(STORAGE_OPEN, timeout=25),
            timeout=180,
        )
    primary = active[0]
    replicas = standby[:2]
    volume = DistributedStorageVolume(clients, replica_count=3)

    with tempfile.TemporaryDirectory(prefix="matrixflow-swarm-storage-") as tempdir:
        source = Path(tempdir) / "synthetic-model-cache.bin"
        remaining = args.storage_test_size
        block = bytes((i * 37 + 11) & 255 for i in range(64 * 1024))
        with source.open("wb") as handle:
            while remaining:
                part = block[:min(len(block), remaining)]
                handle.write(part)
                remaining -= len(part)
        blob_id = "swarm-model-cache-qualification-v1"
        receipt = volume.upload_file(
            source, blob_id, primary_node=primary, replica_nodes=replicas,
            metadata={"kind": "model-cache-fixture", "qualification": True},
            chunk_size=args.storage_chunk_size,
        )
        recovered = Path(tempdir) / "recovered" / source.name
        # Deliberately read from replicas only: this is the worker-loss path.
        readback = volume.download_file(blob_id, recovered, node_order=replicas)
        if recovered.read_bytes() != source.read_bytes():
            raise AssertionError("standby storage readback differs from uploaded model fixture")
        if readback["sha256"] != receipt["sha256"]:
            raise AssertionError("standby readback SHA-256 differs from upload receipt")
        record = {
            "primary": primary, "replicas": replicas,
            "replica_count": receipt["replica_count"],
            "size_bytes": receipt["size_bytes"], "sha256": receipt["sha256"],
            "chunk_size": args.storage_chunk_size,
            "chunks": (receipt["size_bytes"] + args.storage_chunk_size - 1)
                // args.storage_chunk_size,
            "replica_acks": len(receipt["replica_acknowledgements"]),
            "recovered_from": readback["source_node"], "verified": readback["verified"],
        }
        print("MATRIXFLOW_SWARM_STORAGE_PASS", json.dumps(record, sort_keys=True), flush=True)
        return record


def replicate_ready_vm_checkpoints(controller, manager, vm_queue, *, required_replicas=2):
    """Replicate completed worker-local VM checkpoints to distinct online storage nodes."""
    snapshot=manager.snapshot()
    workers=snapshot.get("workers",[])
    clients={}
    for worker in workers:
        worker_id=worker.get("worker_id")
        mux=controller.muxes.get(worker_id) if worker_id else None
        if worker.get("status")!="online" or mux is None or mux._closed.is_set():
            continue
        clients[worker_id]=StorageClient(worker_id,
            lambda mux=mux: mux.open_stream(STORAGE_OPEN,timeout=25),timeout=180)
    if len(clients)<required_replicas+1:
        return []
    replicator=VmCheckpointReplicator(vm_queue.database,clients,required_replicas=required_replicas)
    role_order={"standby":0,"active":1}
    ordered=sorted((w for w in workers if w.get("status")=="online" and w.get("worker_id") in clients),
                   key=lambda w:(role_order.get(w.get("role"),2),w.get("worker_id","")))
    receipts=[]
    for command in vm_queue.list_commands(limit=500):
        if command.get("operation")!="checkpoint" or command.get("state")!="completed":
            continue
        result=command.get("result") or {}
        source=command.get("target_worker")
        command_id=command.get("command_id")
        if source not in clients or not command_id:
            continue
        previous=replicator.get(command_id)
        if previous and previous.get("state")=="complete":
            continue
        if previous and previous.get("state")=="replicating" and time.time()-previous["updated_at"]<120:
            continue
        if previous and previous.get("state")=="failed" and time.time()-previous["updated_at"]<60:
            continue
        targets=[w["worker_id"] for w in ordered if w["worker_id"]!=source][:required_replicas]
        if len(targets)!=required_replicas:
            continue
        try:
            receipt=replicator.replicate(command_id,source,result.get("blob_id"),result.get("sha256"),
                result.get("size_bytes"),result.get("guest_architecture"),targets)
            receipts.append(receipt)
            print("MATRIXFLOW_VM_CHECKPOINT_REPLICATED",json.dumps({
                "command_id":command_id,"source_worker":source,"replica_workers":targets,
                "blob_id":receipt["blob_id"],"sha256":receipt["sha256"],
                "size_bytes":receipt["size_bytes"],"verified":True},sort_keys=True),flush=True)
        except Exception as exc:
            print("MATRIXFLOW_VM_CHECKPOINT_REPLICATION_RETRY",json.dumps({
                "command_id":command_id,"error":str(exc)[:256]},sort_keys=True),flush=True)
    return receipts


def vm_checkpoint_replication_loop(controller, manager, vm_queue, stop_event, *, poll_interval=5):
    """Background reconciler: retry deferred/failed checkpoint replica placement."""
    while not stop_event.wait(poll_interval):
        try:
            replicate_ready_vm_checkpoints(controller,manager,vm_queue,required_replicas=2)
        except Exception as exc:
            print("MATRIXFLOW_VM_CHECKPOINT_REPLICATION_LOOP_ERROR",str(exc)[:256],flush=True)


def run_controller(args):
    workers=tuple(x.strip() for x in args.workers.split(",") if x.strip())
    if len(workers)!=8 or len(set(workers))!=8:
        raise ValueError("the qualification requires exactly eight unique worker IDs")
    manager=HardwarePool(args.database,active_capacity=4,standby_capacity=4,
                         heartbeat_timeout=args.heartbeat_timeout,lease_seconds=args.lease_seconds)
    vm_queue=VmCommandQueue(args.database,lease_seconds=args.lease_seconds)
    registered=threading.Event()
    registration_lock=threading.Lock()
    routes={worker:next(other for other in workers if other!=worker) for worker in workers}
    controller=PoolBridgeController(list(workers),args.repo,args.run_id,args.branch,args.head_sha,
        certfile=args.tls_cert,keyfile=args.tls_key,source_workers=list(workers),
        routes=routes,expected_reports=1,auth_validator=None,bind="127.0.0.1",port=args.port,
        manager=manager,registered_event=registered,registration_lock=registration_lock,vm_queue=vm_queue)
    controller.start()
    replication_stop=threading.Event()
    replication_thread=threading.Thread(target=vm_checkpoint_replication_loop,
        args=(controller,manager,vm_queue,replication_stop),daemon=True,
        name="vm-checkpoint-replication")
    replication_thread.start()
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
        if args.compute_suite:
            print("MATRIXFLOW_COMPUTE_CAMPAIGN_BEGIN", flush=True)
            run_campaign(
                manager,
                timeout_seconds=args.compute_timeout,
                report_path=args.compute_report,
            )
            print("MATRIXFLOW_COMPUTE_CAMPAIGN_END", flush=True)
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
        qualify_swarm_storage(controller, manager, args)
        return 0
    finally:
        replication_stop.set()
        replication_thread.join(timeout=10)
        controller.close()
        if args.checkpoint:
            with manager._connect() as db:
                db.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def run_worker_session(args, record):
    runtime=WorkerRuntime(args.worker_id)
    storage_root = Path(args.storage_root).expanduser() / args.worker_id
    vm_executor=None
    lease_guard=None
    lease_grant=None
    if args.enable_vm_execution:
        from vm_worker import VmWorkerExecutor
        from execution_lease import ExecutionLeaseGuard
        vm_executor=VmWorkerExecutor(
            args.vm_image_root,args.vm_state_root,args.vm_database,args.vm_log_root,
            storage_root=storage_root, max_vcpus=args.vm_max_vcpus,
            max_memory_mb=args.vm_max_memory_mb)
        # A fresh worker session has no surviving monotonic lease deadline.
        # Stop any previously recorded guests before accepting a new epoch.
        startup_stop=vm_executor.stop_all_for_lease_expiry()
        print("MATRIXFLOW_VM_SESSION_STARTUP_RECONCILIATION",json.dumps({
            "worker_id":args.worker_id,**startup_stop}),flush=True)
        if not startup_stop["complete"]:
            raise RuntimeError("cannot acquire a new VM execution lease while prior guests remain unconfirmed")
        def expire_vm_execution(reason):
            result=vm_executor.stop_all_for_lease_expiry()
            print("MATRIXFLOW_VM_LEASE_EXPIRED",json.dumps({
                "worker_id":args.worker_id,"reason":reason,**result}),flush=True)
        lease_guard=ExecutionLeaseGuard(str(args.vm_database)+".execution-lease.sqlite3",
            args.worker_id,expire_vm_execution)
    storage_node = StorageNode(
        args.worker_id, BlobStore(storage_root, chunk_size=args.storage_chunk_size)
    )
    if vm_executor is not None:
        # Restore reads from this worker's local replica through the existing
        # bounded storage protocol over a socketpair; no extra network listener.
        vm_executor.set_storage_client(StorageClient(
            args.worker_id, lambda: storage_node.route_open(STORAGE_OPEN), timeout=180))
    expected=set(x.strip() for x in args.workers.split(",") if x.strip())
    if set(record.get("workers",[]))!=expected or args.worker_id not in expected:
        raise PermissionError("pool rendezvous roster mismatch")
    raw=mux=control=lease_control=None
    lease_renew_stop=threading.Event()
    lease_renew_thread=None
    lease_grant_box=[None]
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
        mux=MuxTunnel(stream,on_open=storage_node.route_open,stream_id_start=2)
        control=mux.open_stream({"kind":CONTROL_KIND},timeout=25)
        if vm_executor is not None:
            lease_control=mux.open_stream({"kind":CONTROL_KIND},timeout=25)
        role=rpc(control,"register",inventory=runtime.inventory,capabilities=runtime.capabilities)["role"]
        print("MATRIXFLOW_POOL_WORKER_REGISTERED",json.dumps({
            "worker_id":args.worker_id,"role":role,"architecture":runtime.inventory["cpu"]["architecture"],
            "logical_cpus":runtime.inventory["cpu"]["logical_cpus"]}),flush=True)
        if lease_guard is not None:
            acquire_deadline=time.monotonic()+12
            while True:
                try:
                    lease_grant=rpc(lease_control,"vm_lease_acquire",ttl_seconds=10)
                    lease_guard.accept(lease_grant,authenticated_worker_id=args.worker_id)
                    lease_grant_box[0]=lease_grant
                    lease_guard.start_watchdog()
                    break
                except RuntimeError:
                    if time.monotonic()>=acquire_deadline:
                        raise
                    time.sleep(0.5)
        if lease_guard is not None:
            def renew_execution_lease():
                while not lease_renew_stop.wait(2.0):
                    current=lease_grant_box[0]
                    try:
                        renewed=rpc(lease_control,"vm_lease_renew",epoch=current["epoch"],
                            lease_id=current["lease_id"],ttl_seconds=10)
                        lease_guard.accept(renewed,authenticated_worker_id=args.worker_id)
                        lease_grant_box[0]=renewed
                    except Exception as exc:
                        print("MATRIXFLOW_VM_LEASE_RENEWAL_ERROR",json.dumps({
                            "worker_id":args.worker_id,"error":type(exc).__name__}),flush=True)
                        if mux._closed.wait(0.1):
                            return
            lease_renew_thread=threading.Thread(target=renew_execution_lease,
                name="hypercloud-lease-renewal",daemon=True)
            lease_renew_thread.start()
        deadline=time.monotonic()+args.duration
        last_heartbeat=0.0
        last_vm_heartbeat=0.0
        while time.monotonic()<deadline:
            try:
                now=time.monotonic()
                if now-last_heartbeat>=args.heartbeat_interval:
                    state=rpc(control,"heartbeat")
                    role=state["role"]
                    last_heartbeat=now
                if vm_executor is not None and now-last_vm_heartbeat>=args.heartbeat_interval:
                    rpc(control,"vm_heartbeat",instances=vm_executor.inventory())
                    last_vm_heartbeat=now
                if vm_executor is not None:
                    for uncertain_command in rpc(control,"vm_reconcile_poll") or []:
                        evidence=vm_executor.reconcile(uncertain_command)
                        rpc(control,"vm_reconcile_result",command_id=uncertain_command["command_id"],
                            evidence=evidence)
                        print("MATRIXFLOW_VM_RECONCILIATION",json.dumps({
                            "worker_id":args.worker_id,"command_id":uncertain_command["command_id"],
                            "outcome":evidence.get("outcome")}),flush=True)
                if role=="active":
                    if vm_executor is not None and lease_guard is not None and lease_guard.status()["authorized"]:
                        vm_command=rpc(control,"vm_claim")
                        if vm_command:
                            try:
                                vm_result=vm_executor.execute(vm_command)
                                if not lease_guard.status()["authorized"]:
                                    stop_result=vm_executor.stop_all_for_lease_expiry()
                                    raise RuntimeError("execution lease expired during VM command; guest stop result: "+
                                                       json.dumps(stop_result,sort_keys=True))
                                rpc(control,"vm_complete",command_id=vm_command["command_id"],
                                    lease_token=vm_command["lease_token"],result=vm_result)
                                print("MATRIXFLOW_VM_COMMAND_RESULT",json.dumps({
                                    "worker_id":args.worker_id,"command_id":vm_command["command_id"],
                                    "operation":vm_command["operation"],"state":"completed",
                                    "result":vm_result}),flush=True)
                            except Exception as vm_exc:
                                rpc(control,"vm_fail",command_id=vm_command["command_id"],
                                    lease_token=vm_command["lease_token"],error=str(vm_exc))
                                print("MATRIXFLOW_VM_COMMAND_RESULT",json.dumps({
                                    "worker_id":args.worker_id,"command_id":vm_command["command_id"],
                                    "operation":vm_command["operation"],"state":"failed",
                                    "error":str(vm_exc)[:256]}),flush=True)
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
        lease_renew_stop.set()
        if lease_renew_thread is not None:
            lease_renew_thread.join(timeout=3)
        renewal_stopped=lease_renew_thread is None or not lease_renew_thread.is_alive()
        current_lease=lease_grant_box[0]
        if renewal_stopped and lease_guard is not None and current_lease is not None and lease_control is not None:
            try:
                rpc(lease_control,"vm_lease_revoke",epoch=current_lease["epoch"],lease_id=current_lease["lease_id"])
                lease_guard.revoke(epoch=current_lease["epoch"],lease_id=current_lease["lease_id"],
                                   authenticated_worker_id=args.worker_id)
            except Exception:
                # If the control path is gone, the local watchdog still expires
                # against its monotonic deadline and attempts the guest stop.
                pass
        if lease_control is not None:
            try: lease_control.close()
            except OSError: pass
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
    c.add_argument("--workers",default=",".join(DEFAULT_WORKERS))
    c.add_argument("--generation",type=int,default=1)
    c.add_argument("--phase",choices=("initial","takeover"),default="initial")
    c.add_argument("--checkpoint",action="store_true")
    c.add_argument("--storage-test-size",type=int,default=5*1024*1024)
    c.add_argument("--storage-chunk-size",type=int,default=1024*1024)
    c.add_argument("--compute-suite",action="store_true",
                   help="run the large allowlisted eight-worker compute campaign before failover qualification")
    c.add_argument("--compute-timeout",type=float,default=900.0)
    c.add_argument("--compute-report",default="compute-campaign-report.json")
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
    w.add_argument("--enable-vm-execution",action="store_true",
                   help="enable typed VM command polling against a pre-provisioned local image catalogue")
    w.add_argument("--vm-image-root",default=os.getenv("MATRIXFLOW_VM_IMAGE_ROOT","matrixflow-vm-images"))
    w.add_argument("--vm-state-root",default=os.getenv("MATRIXFLOW_VM_STATE_ROOT","matrixflow-vms"))
    w.add_argument("--vm-database",default=os.getenv("MATRIXFLOW_VM_DB","matrixflow-vms.sqlite3"))
    w.add_argument("--vm-log-root",default=os.getenv("MATRIXFLOW_VM_LOG_ROOT","matrixflow-vm-logs"))
    w.add_argument("--vm-max-vcpus",type=int,default=4)
    w.add_argument("--vm-max-memory-mb",type=int,default=4096)
    w.add_argument("--storage-root",default=os.getenv("MATRIXFLOW_STORAGE_ROOT","matrixflow-storage"))
    w.add_argument("--storage-chunk-size",type=int,default=1024*1024)
    args=parser.parse_args()
    if not all((args.github_token,args.repo,args.run_id)):
        parser.error("GitHub token, repository and run ID are required")
    if args.mode=="worker":
        if not 1 <= args.storage_chunk_size <= 16 * 1024 * 1024:
            parser.error("storage chunk size must be between 1 byte and 16 MiB")
    if args.mode=="controller":
        if not all((args.branch,args.head_sha)): parser.error("controller requires branch and head SHA")
        if args.storage_test_size <= 0 or args.storage_test_size > 128 * 1024 * 1024:
            parser.error("storage test size must be between 1 byte and 128 MiB")
        if args.compute_timeout <= 0 or args.compute_timeout > 3600:
            parser.error("compute timeout must be between 0 and 3600 seconds")
        if not 1 <= args.storage_chunk_size <= 16 * 1024 * 1024:
            parser.error("storage chunk size must be between 1 byte and 16 MiB")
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
