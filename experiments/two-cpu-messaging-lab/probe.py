#!/usr/bin/env python3
"""Best-effort, explicit package probes for the MatrixFlow two-runner lab."""
from __future__ import annotations

import asyncio
import importlib.metadata
import json
import os
import socket
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = []


def record(name, status, started, details=None):
    RESULTS.append({
        "name": name,
        "status": status,
        "elapsed_seconds": round(time.perf_counter() - started, 4),
        "details": details or {},
    })


def version(package):
    try:
        return importlib.metadata.version(package)
    except Exception:
        return "unknown"


def probe_zmq():
    started = time.perf_counter()
    ctx = None
    receiver = sender = None
    try:
        import zmq
        ctx = zmq.Context()
        receiver = ctx.socket(zmq.PAIR)
        sender = ctx.socket(zmq.PAIR)
        # Exercise the actual TCP transport rather than an in-process queue.
        receiver.setsockopt(zmq.RCVTIMEO, 5000)
        sender.setsockopt(zmq.RCVTIMEO, 5000)
        sender.setsockopt(zmq.SNDTIMEO, 5000)
        receiver.setsockopt(zmq.LINGER, 0)
        sender.setsockopt(zmq.LINGER, 0)
        port = receiver.bind_to_random_port(
            "tcp://127.0.0.1", min_port=20000, max_port=60000
        )
        endpoint = f"tcp://127.0.0.1:{port}"
        sender.connect(endpoint)
        request = {"kind": "matrixflow-probe", "value": 42}
        sender.send_json(request)
        received = receiver.recv_json()
        receiver.send_json({"ack": received["value"], "transport": "tcp"})
        reply = sender.recv_json()
        assert received == request
        assert reply == {"ack": 42, "transport": "tcp"}
        record("zeromq", "passed", started, {
            "version": zmq.__version__,
            "transport": "TCP PAIR bidirectional round-trip",
            "endpoint": endpoint,
            "payload": received,
            "reply": reply,
        })
    except Exception as exc:
        record("zeromq", "failed", started, {"error": repr(exc)})
    finally:
        for sock in (sender, receiver):
            if sock is not None:
                sock.close(linger=0)
        if ctx is not None:
            ctx.term()


def probe_nats():
    started = time.perf_counter()
    async def run():
        import nats
        nc = await nats.connect(
            os.getenv("NATS_URL", "nats://127.0.0.1:4222"),
            connect_timeout=3,
            max_reconnect_attempts=0,
        )
        js = nc.jetstream()
        stream_name = "MF_LAB"
        try:
            await js.delete_stream(stream_name)
        except Exception:
            pass
        await js.add_stream(name=stream_name, subjects=["mf.lab.>"])
        ack = await js.publish("mf.lab.probe", b"matrixflow-jetstream-checksum-42")
        sub = await js.pull_subscribe("mf.lab.probe", durable="mf-lab-consumer")
        messages = await sub.fetch(1, timeout=5)
        payload = messages[0].data.decode()
        await messages[0].ack()
        await nc.close()
        assert payload == "matrixflow-jetstream-checksum-42"
        return {"stream": stream_name, "sequence": ack.seq, "payload_verified": True}
    try:
        details = asyncio.run(run())
        details["version"] = version("nats-py")
        record("nats_jetstream", "passed", started, details)
    except Exception as exc:
        record("nats_jetstream", "failed", started, {"error": repr(exc)})


def probe_mpi():
    started = time.perf_counter()
    code = r'''
from mpi4py import MPI
comm = MPI.COMM_WORLD
rank = comm.Get_rank()
size = comm.Get_size()
value = rank + 1
total = comm.allreduce(value, op=MPI.SUM)
assert size == 2, (size, rank)
assert total == 3, (size, total)
if rank == 0:
    print("MPI_OK size=%d allreduce_sum=%d" % (size, total))
'''
    try:
        env = dict(os.environ)
        env["OMPI_ALLOW_RUN_AS_ROOT"] = "1"
        env["OMPI_ALLOW_RUN_AS_ROOT_CONFIRM"] = "1"
        proc = subprocess.run(
            ["mpirun", "--oversubscribe", "-n", "2", sys.executable, "-c", code],
            text=True, capture_output=True, timeout=45, env=env,
        )
        if proc.returncode != 0:
            raise RuntimeError((proc.stdout + proc.stderr)[-4000:])
        record("openmpi_mpi4py", "passed", started, {
            "version": version("mpi4py"),
            "ranks": 2,
            "result": proc.stdout.strip(),
        })
    except Exception as exc:
        record("openmpi_mpi4py", "failed", started, {"error": repr(exc)})


def probe_ucx():
    started = time.perf_counter()
    try:
        proc = subprocess.run(["ucx_info", "-v"], text=True, capture_output=True, timeout=10)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr[-2000:])
        record("ucx_native", "passed", started, {
            "version_output": (proc.stdout or proc.stderr).strip()[:1200],
            "note": "Native UCX installation verified; no RDMA or cross-host RMA claim.",
        })
    except FileNotFoundError:
        record("ucx_native", "skipped", started, {"reason": "ucx_info not installed"})
    except Exception as exc:
        record("ucx_native", "failed", started, {"error": repr(exc)})


def probe_dask():
    started = time.perf_counter()
    try:
        from dask.distributed import Client, LocalCluster
        cluster = LocalCluster(
            n_workers=2, threads_per_worker=1, processes=True,
            dashboard_address=None,
        )
        client = Client(cluster)
        futures = [client.submit(lambda x: x * x, n) for n in range(1, 9)]
        values = client.gather(futures)
        client.close()
        cluster.close()
        assert values == [1, 4, 9, 16, 25, 36, 49, 64]
        record("dask_distributed", "passed", started, {
            "version": version("distributed"),
            "workers": 2,
            "worker_mode": "separate processes",
            "tasks": len(values),
            "sum": sum(values),
        })
    except Exception as exc:
        record("dask_distributed", "failed", started, {"error": repr(exc)})


def probe_ray():
    started = time.perf_counter()
    try:
        import ray
        ray.init(num_cpus=2, include_dashboard=False, logging_level="ERROR")
        @ray.remote
        def square(x):
            return x * x
        values = ray.get([square.remote(n) for n in range(1, 9)], timeout=45)
        ray.shutdown()
        assert values == [1, 4, 9, 16, 25, 36, 49, 64]
        record("ray", "passed", started, {
            "version": ray.__version__,
            "logical_cpus": 2,
            "tasks": len(values),
            "sum": sum(values),
        })
    except Exception as exc:
        try:
            import ray
            ray.shutdown()
        except Exception:
            pass
        record("ray", "failed", started, {"error": repr(exc)})


def main():
    report = {
        "runner": os.getenv("RUNNER_NAME", socket.gethostname()),
        "python": sys.version,
        "platform": sys.platform,
        "probes": [],
    }
    # The service container may take a few seconds to become ready.
    ready = False
    for _ in range(30):
        try:
            with socket.create_connection(("127.0.0.1", 4222), timeout=1):
                ready = True
                break
        except OSError:
            time.sleep(1)
    if ready:
        probe_nats()
    else:
        record("nats_jetstream", "failed", time.perf_counter(), {
            "error": "NATS service did not become reachable on localhost:4222"
        })

    probe_zmq()
    probe_mpi()
    probe_ucx()
    probe_dask()
    probe_ray()
    report["probes"] = RESULTS
    report["summary"] = {
        "passed": sum(p["status"] == "passed" for p in RESULTS),
        "failed": sum(p["status"] == "failed" for p in RESULTS),
        "skipped": sum(p["status"] == "skipped" for p in RESULTS),
    }
    output = Path(os.getenv("REPORT_PATH", "messaging-report.json"))
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if report["summary"]["failed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
