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
if _STORAGE_PATH not in sys.path:
    sys.path.insert(0, _STORAGE_PATH)

from pool_manager import HardwarePool
from worker import WorkerRuntime, mandelbrot_tile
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
        super().__init__(*args,**kwargs)

    def route_open(self,source,metadata):
        if metadata=={"kind":CONTROL_KIND}:
            if source not in self.workers:
                raise PermissionError("unauthorized pool control source")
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
        materialized = clients[replicas[0]].materialize(blob_id, source.name)
        if (not materialized.get("verified")
                or materialized.get("sha256") != receipt["sha256"]
                or materialized.get("size_bytes") != receipt["size_bytes"]):
            raise AssertionError("standby failed to materialize the verified model-cache file")
        record = {
            "primary": primary, "replicas": replicas,
            "replica_count": receipt["replica_count"],
            "size_bytes": receipt["size_bytes"], "sha256": receipt["sha256"],
            "chunk_size": args.storage_chunk_size,
            "chunks": (receipt["size_bytes"] + args.storage_chunk_size - 1)
                // args.storage_chunk_size,
            "replica_acks": len(receipt["replica_acknowledgements"]),
            "recovered_from": readback["source_node"],
            "materialized_on": materialized["node_id"],
            "materialized_path": materialized["path"],
            "verified": readback["verified"] and materialized["verified"],
        }
        print("MATRIXFLOW_SWARM_STORAGE_PASS", json.dumps(record, sort_keys=True), flush=True)

        if args.hf_repository:
            from model_cache import ModelCacheGateway
            durable_store = None
            if args.hf_durable_archive:
                from object_store import S3CompatibleObjectStore
                durable_store = S3CompatibleObjectStore.from_environment()
            gateway = ModelCacheGateway(volume, durable_store=durable_store)
            hf_receipt = gateway.cache_huggingface_model(
                args.hf_repository,
                args.hf_revision,
                primary_node=primary,
                replica_nodes=replicas,
                weight_patterns=args.hf_weight_pattern or None,
                max_total_bytes=args.hf_max_total_bytes or None,
            )
            materialize_node = args.hf_materialize_node or replicas[0]
            if materialize_node not in clients:
                raise ValueError("requested model materialization node is not online")
            local_model = gateway.materialize_model_files(
                hf_receipt, materialize_node,
            )
            hf_record = {
                "repository": hf_receipt["repository"],
                "requested_revision": hf_receipt["requested_revision"],
                "resolved_revision": hf_receipt["resolved_revision"],
                "file_count": hf_receipt["file_count"],
                "selected_weight_files": hf_receipt["selected_weight_files"],
                "known_total_size_bytes": hf_receipt["known_total_size_bytes"],
                "primary_node": primary, "replica_nodes": replicas,
                "materialized_on": materialize_node,
                "materialized_file_count": local_model["file_count"],
                "verified": local_model["verified"],
                "durable_archive_enabled": durable_store is not None,
                "manifest_sha256": hf_receipt["manifest_sha256"],
            }
            print("MATRIXFLOW_LLM_MODEL_CACHE_PASS", json.dumps(hf_record, sort_keys=True), flush=True)
        elif args.hf_durable_archive:
            raise ValueError("--hf-durable-archive requires --hf-repository")
        return record


def run_controller(args):
    workers=tuple(x.strip() for x in args.workers.split(",") if x.strip())
    if len(workers)!=8 or len(set(workers))!=8:
        raise ValueError("the qualification requires exactly eight unique worker IDs")
    manager=HardwarePool(args.database,active_capacity=args.active_capacity,standby_capacity=args.standby_capacity,
                         heartbeat_timeout=args.heartbeat_timeout,lease_seconds=args.lease_seconds)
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
        "workers":workers,"active_capacity":args.active_capacity,"standby_capacity":args.standby_capacity,
        "heartbeat_timeout":args.heartbeat_timeout,"lease_seconds":args.lease_seconds}),flush=True)
    try:
        if args.phase=="takeover":
            if not controller.ready.wait(args.timeout):
                raise TimeoutError("workers did not reconnect to replacement controller")
            deadline=time.monotonic()+args.timeout
            while time.monotonic()<deadline:
                state=manager.snapshot()
                if len(state["workers"])==8 and state["pool"]["active_online"]==args.active_capacity and state["pool"]["standby_online"]==args.standby_capacity:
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
            if len(snap["workers"])==8 and snap["pool"]["active_online"]==args.active_capacity and snap["pool"]["standby_online"]==args.standby_capacity:
                break
            time.sleep(.25)
        else:
            raise TimeoutError("all eight workers did not register into active/standby slots")
        if args.phase=="benchmark":
            active=sorted(w["worker_id"] for w in manager.snapshot()["workers"]
                          if w["role"]=="active" and w["status"]=="online")
            if len(active)!=8:
                raise AssertionError(f"benchmark requires eight active workers, found {len(active)}")
            stages=[]
            full_width=1024; full_height=1024; tile_size=64; max_iter=80
            for worker_count in (1,2,4,8):
                selected=active[:worker_count]
                task_specs=[]
                tile_index=0
                for y0 in range(0,full_height,tile_size):
                    for x0 in range(0,full_width,tile_size):
                        worker_id=selected[tile_index % worker_count]
                        payload={"full_width":full_width,"full_height":full_height,
                                 "x0":x0,"y0":y0,"width":tile_size,"height":tile_size,
                                 "max_iter":max_iter}
                        expected=mandelbrot_tile(payload)
                        task_id=f"hypercloud-mandelbrot-{worker_count}-{tile_index:03d}"
                        task_specs.append((task_id,worker_id,expected,payload))
                        tile_index+=1
                started=time.monotonic()
                for task_id,worker_id,expected,payload in task_specs:
                    manager.submit(task_id,"mandelbrot.tile",payload,
                        requirements={"initial_worker_id":worker_id,
                                      "fallback_worker_ids":list(selected)},max_attempts=2)
                deadline=time.monotonic()+args.failover_timeout
                while time.monotonic()<deadline:
                    states=[manager.task(item[0]) for item in task_specs]
                    if all(t["status"]=="completed" for t in states):
                        break
                    if any(t["status"]=="failed" for t in states):
                        raise RuntimeError(f"benchmark stage {worker_count} contains failed tasks")
                    time.sleep(.1)
                else:
                    raise TimeoutError(f"{worker_count}-worker Mandelbrot stage timed out")
                elapsed=time.monotonic()-started
                states=[manager.task(item[0]) for item in task_specs]
                distribution={}
                total_pixels=0
                affinity_fallbacks=[]
                worker_compute_seconds={}
                backend_counts={}
                for task,(task_id,assigned,expected,payload) in zip(states,task_specs):
                    result=task["result"] or {}
                    output=result.get("output",{})
                    actual_worker=task["worker_id"]
                    if actual_worker not in selected:
                        raise AssertionError(f"{task_id} executed outside the selected worker set")
                    if actual_worker!=assigned:
                        assigned_state=manager.worker(assigned)
                        if assigned_state["status"]=="online" and time.time()-assigned_state["last_seen"]<=manager.heartbeat_timeout:
                            raise AssertionError(f"{task_id} bypassed a healthy affinity target")
                        affinity_fallbacks.append({"task_id":task_id,"from":assigned,"to":actual_worker})
                    if output.get("sha256")!=expected["sha256"] or output.get("pixels")!=expected["pixels"]:
                        raise AssertionError(f"{task_id} failed deterministic tile verification")
                    distribution[actual_worker]=distribution.get(actual_worker,0)+1
                    total_pixels+=output["pixels"]
                    compute_seconds=max(0.0,float(result.get("finished_at",0))-float(result.get("started_at",0)))
                    worker_compute_seconds[actual_worker]=worker_compute_seconds.get(actual_worker,0.0)+compute_seconds
                    backend=output.get("backend","python-reference")
                    backend_counts[backend]=backend_counts.get(backend,0)+1
                if not affinity_fallbacks and set(distribution)!=set(selected):
                    raise AssertionError(f"not all selected workers received work: {distribution}")
                record={"workers_requested":worker_count,"workers_used":len(distribution),
                        "tasks":len(states),"pixels":total_pixels,
                        "wall_seconds":elapsed,"pixels_per_second":total_pixels/elapsed,
                        "tasks_per_worker":distribution,"affinity_fallbacks":affinity_fallbacks,
                        "worker_compute_seconds":sum(worker_compute_seconds.values()),
                        "worker_compute_seconds_by_worker":worker_compute_seconds,
                        "backend_counts":backend_counts}
                stages.append(record)
                print("MATRIXFLOW_HYPERCLOUD_SCALING_STAGE",json.dumps(record,sort_keys=True),flush=True)
            # Run the same 8-worker workload through the Python reference path
            # to isolate native-kernel savings from transport/scheduler overhead.
            python_specs=[]
            for tile_index,(y0,x0) in enumerate(
                ((y,x) for y in range(0,full_height,tile_size)
                       for x in range(0,full_width,tile_size))):
                payload={"full_width":full_width,"full_height":full_height,
                         "x0":x0,"y0":y0,"width":tile_size,"height":tile_size,
                         "max_iter":max_iter,"force_python_reference":True}
                expected=mandelbrot_tile(payload)
                worker_id=active[tile_index % len(active)]
                python_specs.append((f"hypercloud-mandelbrot-python-reference-{tile_index:03d}",
                                     worker_id,expected,payload))
            python_started=time.monotonic()
            for task_id,worker_id,expected,payload in python_specs:
                manager.submit(task_id,"mandelbrot.tile",payload,
                    requirements={"initial_worker_id":worker_id,
                                  "fallback_worker_ids":list(active)},max_attempts=2)
            python_deadline=time.monotonic()+args.failover_timeout
            while time.monotonic()<python_deadline:
                python_states=[manager.task(item[0]) for item in python_specs]
                if all(t["status"]=="completed" for t in python_states):
                    break
                if any(t["status"]=="failed" for t in python_states):
                    raise RuntimeError("Python-reference stage contains failed tasks")
                time.sleep(.1)
            else:
                raise TimeoutError("8-worker Python-reference stage timed out")
            python_elapsed=time.monotonic()-python_started
            python_states=[manager.task(item[0]) for item in python_specs]
            python_distribution={}
            python_compute={}
            for task,(task_id,assigned,expected,payload) in zip(python_states,python_specs):
                result=task["result"] or {}
                output=result.get("output",{})
                if task["worker_id"] not in active:
                    raise AssertionError(f"{task_id} executed outside the active worker set")
                if output.get("sha256")!=expected["sha256"] or output.get("pixels")!=expected["pixels"]:
                    raise AssertionError(f"{task_id} failed Python-reference tile verification")
                python_distribution[task["worker_id"]]=python_distribution.get(task["worker_id"],0)+1
                duration=max(0.0,float(result.get("finished_at",0))-float(result.get("started_at",0)))
                python_compute[task["worker_id"]]=python_compute.get(task["worker_id"],0.0)+duration
            if set(python_distribution)!=set(active):
                raise AssertionError(f"Python-reference stage did not use all workers: {python_distribution}")
            python_record={"backend":"python-reference","workers_available":8,
                           "tasks":len(python_states),"pixels":full_width*full_height,
                           "wall_seconds":python_elapsed,
                           "pixels_per_second":(full_width*full_height)/python_elapsed,
                           "worker_compute_seconds":sum(python_compute.values()),
                           "worker_compute_seconds_by_worker":python_compute,
                           "tasks_per_worker":python_distribution}
            print("MATRIXFLOW_HYPERCLOUD_PYTHON_REFERENCE_STAGE",
                  json.dumps(python_record,sort_keys=True),flush=True)

            # Also measure the natural scheduler without worker affinity.
            free_specs=[]
            for tile_index,(y0,x0) in enumerate(
                ((y,x) for y in range(0,full_height,tile_size)
                       for x in range(0,full_width,tile_size))):
                payload={"full_width":full_width,"full_height":full_height,
                         "x0":x0,"y0":y0,"width":tile_size,"height":tile_size,
                         "max_iter":max_iter}
                expected=mandelbrot_tile(payload)
                free_specs.append((f"hypercloud-mandelbrot-unpinned-{tile_index:03d}",expected,payload))
            free_started=time.monotonic()
            for task_id,expected,payload in free_specs:
                manager.submit(task_id,"mandelbrot.tile",payload,max_attempts=2)
            free_deadline=time.monotonic()+args.failover_timeout
            while time.monotonic()<free_deadline:
                free_states=[manager.task(item[0]) for item in free_specs]
                if all(t["status"]=="completed" for t in free_states):
                    break
                if any(t["status"]=="failed" for t in free_states):
                    raise RuntimeError("unconstrained scheduler stage contains failed tasks")
                time.sleep(.1)
            else:
                raise TimeoutError("unconstrained 8-worker scheduler stage timed out")
            free_elapsed=time.monotonic()-free_started
            free_states=[manager.task(item[0]) for item in free_specs]
            free_distribution={}
            free_compute={}
            free_backends={}
            for task,(task_id,expected,payload) in zip(free_states,free_specs):
                result=task["result"] or {}
                output=result.get("output",{})
                if task["worker_id"] not in active:
                    raise AssertionError(f"{task_id} executed on an unknown worker")
                if output.get("sha256")!=expected["sha256"] or output.get("pixels")!=expected["pixels"]:
                    raise AssertionError(f"{task_id} failed unconstrained tile verification")
                free_distribution[task["worker_id"]]=free_distribution.get(task["worker_id"],0)+1
                duration=max(0.0,float(result.get("finished_at",0))-float(result.get("started_at",0)))
                free_compute[task["worker_id"]]=free_compute.get(task["worker_id"],0.0)+duration
                backend=output.get("backend","python-reference")
                free_backends[backend]=free_backends.get(backend,0)+1
            free_record={"workers_available":8,"tasks":len(free_states),"pixels":full_width*full_height,
                         "wall_seconds":free_elapsed,"pixels_per_second":(full_width*full_height)/free_elapsed,
                         "tasks_per_worker":free_distribution,
                         "worker_compute_seconds":sum(free_compute.values()),
                         "worker_compute_seconds_by_worker":free_compute,
                         "backend_counts":free_backends}
            print("MATRIXFLOW_HYPERCLOUD_UNPINNED_STAGE",json.dumps(free_record,sort_keys=True),flush=True)
            print("MATRIXFLOW_HYPERCLOUD_POOL_SCALED_MANDELBROT_PASS",
                  json.dumps({"workers":active,"stages":stages,
                              "python_reference_stage":python_record,
                              "unconstrained_stage":free_record},sort_keys=True),flush=True)
            return 0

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
        controller.close()
        if args.checkpoint:
            with manager._connect() as db:
                db.execute("PRAGMA wal_checkpoint(TRUNCATE)")


def run_worker_session(args, record):
    runtime=WorkerRuntime(args.worker_id)
    storage_root = Path(args.storage_root).expanduser() / args.worker_id
    storage_node = StorageNode(
        args.worker_id, BlobStore(storage_root, chunk_size=args.storage_chunk_size)
    )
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
        mux=MuxTunnel(stream,on_open=storage_node.route_open,stream_id_start=2)
        control=mux.open_stream({"kind":CONTROL_KIND},timeout=25)
        role=rpc(control,"register",inventory=runtime.inventory,capabilities=runtime.capabilities)["role"]
        print("MATRIXFLOW_POOL_WORKER_REGISTERED",json.dumps({
            "worker_id":args.worker_id,"role":role,"architecture":runtime.inventory["cpu"]["architecture"],
            "logical_cpus":runtime.inventory["cpu"]["logical_cpus"]}),flush=True)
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
                            "status":result["status"],"backend":result.get("output",{}).get("backend","python-reference"),
                            "sha256":result.get("output",{}).get("sha256")}),flush=True)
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
    c.add_argument("--workers",default=",".join(DEFAULT_WORKERS))
    c.add_argument("--generation",type=int,default=1)
    c.add_argument("--phase",choices=("initial","takeover","benchmark"),default="initial")
    c.add_argument("--active-capacity",type=int,default=4)
    c.add_argument("--standby-capacity",type=int,default=4)
    c.add_argument("--checkpoint",action="store_true")
    c.add_argument("--storage-test-size",type=int,default=5*1024*1024)
    c.add_argument("--storage-chunk-size",type=int,default=1024*1024)
    c.add_argument("--hf-repository",default=os.getenv("MATRIXFLOW_HF_REPOSITORY"))
    c.add_argument("--hf-revision",default=os.getenv("MATRIXFLOW_HF_REVISION","main"))
    c.add_argument("--hf-weight-pattern",action="append",default=[])
    c.add_argument("--hf-max-total-bytes",type=int,default=0)
    c.add_argument("--hf-materialize-node",default=os.getenv("MATRIXFLOW_HF_MATERIALIZE_NODE",""))
    c.add_argument("--hf-durable-archive",action="store_true")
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
        if not 1 <= args.storage_chunk_size <= 16 * 1024 * 1024:
            parser.error("storage chunk size must be between 1 byte and 16 MiB")
        if args.hf_max_total_bytes < 0:
            parser.error("--hf-max-total-bytes cannot be negative")
        if args.hf_durable_archive and not args.hf_repository:
            parser.error("--hf-durable-archive requires --hf-repository")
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
