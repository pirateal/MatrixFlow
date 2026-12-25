#!/usr/bin/env python3
"""Local eight-node NATS leaf/WebSocket integration test.

Worker 0 is the hub; workers 1..7 are independent NATS leaf servers. This
validates NATS leaf routing and the WebSocket transport on one Linux host.
It deliberately does not claim cross-VM or public-tunnel validation.
"""
import argparse
import asyncio
import json
import os
import shutil
import signal
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

import nats

WORKERS = 8
BASE_CLIENT_PORT = 4522
HUB_WS_PORT = 4922
HUB_LEAF_PORT = 4923


def latest_server_asset():
    url = "https://api.github.com/repos/nats-io/nats-server/releases/latest"
    request = urllib.request.Request(url, headers={"Accept": "application/vnd.github+json", "User-Agent": "MatrixFlow-NATS-test"})
    with urllib.request.urlopen(request, timeout=30) as response:
        release = json.load(response)
    assets = release.get("assets", [])
    match = next((a for a in assets if a["name"].endswith("linux-amd64.tar.gz") and "nats-server" in a["name"]), None)
    if not match:
        raise RuntimeError(f"No linux-amd64 nats-server release asset for {release.get('tag_name')}")
    return release.get("tag_name"), match["browser_download_url"]


def write_config(path: Path, worker: int):
    if worker == 0:
        config = f"""
server_name: mf-worker-0-hub
host: 127.0.0.1
port: {BASE_CLIENT_PORT}
leafnodes {{
  listen: "127.0.0.1:{HUB_LEAF_PORT}"
}}
websocket {{
  listen: "127.0.0.1:{HUB_WS_PORT}"
  no_tls: true
}}
"""
    else:
        config = f"""
server_name: mf-worker-{worker}
host: 127.0.0.1
port: {BASE_CLIENT_PORT + worker}
leafnodes {{
  remotes: [
    {{ urls: ["ws://127.0.0.1:{HUB_WS_PORT}"] }}
  ]
}}
"""
    path.write_text(config, encoding="utf-8")


async def connect_worker(worker: int):
    url = f"nats://127.0.0.1:{BASE_CLIENT_PORT + worker}"
    last_error = None
    for _ in range(60):
        try:
            return await nats.connect(servers=[url], name=f"matrixflow-worker-{worker}", connect_timeout=2, max_reconnect_attempts=0)
        except Exception as exc:
            last_error = exc
            await asyncio.sleep(0.5)
    raise RuntimeError(f"worker {worker} NATS client could not connect: {last_error}")


async def run_mesh():
    clients = []
    queues = [[] for _ in range(WORKERS)]
    expected = WORKERS * (WORKERS - 1)
    event = asyncio.Event()
    received = set()
    started = time.perf_counter()

    async def receive_for(worker, msg):
        try:
            payload = json.loads(msg.data.decode("utf-8"))
            src, dst, seq = payload["src"], payload["dst"], payload["seq"]
            if dst != worker or src == dst or not (0 <= src < WORKERS):
                raise RuntimeError(f"misrouted message: {payload}")
            key = (src, dst)
            if key in received:
                raise RuntimeError(f"duplicate message: {payload}")
            received.add(key)
            queues[worker].append(payload)
            if len(received) == expected:
                event.set()
        except Exception as exc:
            print(f"NATS_RECEIVER_ERROR={exc}", flush=True)
            event.set()

    try:
        for worker in range(WORKERS):
            clients.append(await connect_worker(worker))
        for worker, client in enumerate(clients):
            async def callback(msg, w=worker):
                await receive_for(w, msg)
            await client.subscribe(f"mf.mesh.worker.{worker}.>", cb=callback)
            await client.flush(timeout=10)

        # Allow subscription interest to propagate across the seven leaf links.
        await asyncio.sleep(2)
        for src, client in enumerate(clients):
            for dst in range(WORKERS):
                if src == dst:
                    continue
                body = json.dumps({"src": src, "dst": dst, "seq": f"{src:02d}-{dst:02d}"}).encode()
                await client.publish(f"mf.mesh.worker.{dst}.from.{src}", body)
            await client.flush(timeout=10)

        try:
            await asyncio.wait_for(event.wait(), timeout=30)
        except asyncio.TimeoutError:
            pass

        if len(received) != expected:
            missing = sorted((src, dst) for src in range(WORKERS) for dst in range(WORKERS) if src != dst and (src, dst) not in received)
            raise RuntimeError(f"mesh incomplete: received {len(received)}/{expected}; missing={missing}")

        elapsed_ms = (time.perf_counter() - started) * 1000
        print(f"NATS_WORKERS={WORKERS}")
        print(f"NATS_LEAF_NODES={WORKERS - 1}")
        print(f"NATS_TRANSPORT=WEBSOCKET")
        print(f"NATS_DIRECTED_MESSAGES={expected}")
        print(f"NATS_BIDIRECTIONAL_ALL_TO_ALL=PASS")
        print(f"NATS_MESSAGE_INTEGRITY=PASS")
        print(f"NATS_ELAPSED_MS={elapsed_ms:.2f}")
    finally:
        for client in clients:
            try:
                await client.drain()
            except Exception:
                pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", type=Path, default=Path(tempfile.mkdtemp(prefix="mf-nats-")))
    args = parser.parse_args()
    workdir = args.workdir.resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    binary = workdir / "nats-server"
    tag, asset_url = latest_server_asset()
    archive = workdir / "nats-server.tar.gz"
    print(f"NATS_SERVER_RELEASE={tag}")
    urllib.request.urlretrieve(asset_url, archive)
    shutil.unpack_archive(str(archive), str(workdir))
    candidates = list(workdir.glob("*/nats-server")) + list(workdir.glob("nats-server"))
    extracted = next((p for p in candidates if p.is_file()), None)
    if extracted is None:
        raise RuntimeError("nats-server binary missing from release archive")
    if extracted != binary:
        shutil.copy2(extracted, binary)
    binary.chmod(0o755)

    processes = []
    logs = []
    try:
        for worker in range(WORKERS):
            config = workdir / f"worker-{worker}.conf"
            log_path = workdir / f"worker-{worker}.log"
            write_config(config, worker)
            log = log_path.open("w", encoding="utf-8")
            logs.append(log)
            proc = subprocess.Popen([str(binary), "-c", str(config)], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            processes.append(proc)
        time.sleep(1)
        for worker, proc in enumerate(processes):
            if proc.poll() is not None:
                log_file = workdir / f"worker-{worker}.log"
                detail = log_file.read_text(encoding="utf-8", errors="replace") if log_file.exists() else "(no log)"
                raise RuntimeError(f"NATS server {worker} exited early; log follows:\n{detail}")
        asyncio.run(run_mesh())
        print("NATS_LOCAL_EIGHT_NODE_VALIDATION=PASS")
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
        for proc in processes:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
        for log in logs:
            log.close()
        print("NATS_PROCESSES_CLEANED=PASS")


if __name__ == "__main__":
    main()
