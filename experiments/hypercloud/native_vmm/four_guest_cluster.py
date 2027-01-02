#!/usr/bin/env python3
"""Minimal stdlib-only bidirectional KVM cluster qualification harness.

Node 0 is the controller. Nodes 1-3 expose TCP worker services and send
completion receipts back to node 0 over a second TCP connection.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import socket
import socketserver
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed


CALLBACK_HOST = "0.0.0.0"
CALLBACK_PORT = 9200
WORKER_PORT = 9100
MAX_LINE = 5 * 1024 * 1024


def calculate(payload: bytes, rounds: int) -> tuple[str, str, int]:
    input_sha = hashlib.sha256(payload).hexdigest()
    digest = hashlib.sha256(payload).digest()
    prefix = payload[:4096]
    for _ in range(rounds):
        digest = hashlib.sha256(digest + prefix).digest()
    return input_sha, digest.hex(), sum(payload)


class CallbackState:
    def __init__(self, expected: int):
        self.expected = expected
        self.receipts: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.event = threading.Event()

    def add(self, item: dict) -> None:
        with self.lock:
            self.receipts[item["worker_id"]] = item
            if len(self.receipts) >= self.expected:
                self.event.set()


class CallbackHandler(socketserver.StreamRequestHandler):
    def handle(self):
        raw = self.rfile.readline(MAX_LINE)
        try:
            item = json.loads(raw)
            self.server.state.add(item)
            self.wfile.write(b'{"ack":true}\n')
        except Exception as exc:
            self.wfile.write((json.dumps({"ack": False, "error": str(exc)}) + "\n").encode())


class CallbackServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, state):
        self.state = state
        super().__init__(address, CallbackHandler)


class WorkerHandler(socketserver.StreamRequestHandler):
    def handle(self):
        raw = self.rfile.readline(MAX_LINE)
        if not raw:
            return
        request = json.loads(raw)
        payload = base64.b64decode(request["payload_b64"], validate=True)
        input_sha, work_digest, byte_sum = calculate(payload, int(request["rounds"]))
        result = {
            "task_id": request["task_id"],
            "worker_id": self.server.worker_id,
            "payload_bytes": len(payload),
            "rounds": int(request["rounds"]),
            "input_sha256": input_sha,
            "work_digest": work_digest,
            "byte_sum": byte_sum,
        }
        self.wfile.write((json.dumps(result, sort_keys=True) + "\n").encode())

        callback = (json.dumps(result, sort_keys=True) + "\n").encode()
        last_error = None
        for attempt in range(20):
            try:
                with socket.create_connection((self.server.controller, CALLBACK_PORT), timeout=4) as conn:
                    conn.sendall(callback)
                    ack = conn.makefile("rb").readline(4096)
                    if json.loads(ack).get("ack") is True:
                        return
            except Exception as exc:
                last_error = str(exc)
                time.sleep(0.25)
        raise RuntimeError(f"controller callback failed: {last_error}")


class WorkerServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, worker_id, controller):
        self.worker_id = worker_id
        self.controller = controller
        super().__init__(address, WorkerHandler)


def run_worker(args):
    server = WorkerServer(("0.0.0.0", WORKER_PORT), args.worker_id, args.controller)
    print(json.dumps({
        "event": "worker_ready",
        "worker_id": args.worker_id,
        "listen": f"0.0.0.0:{WORKER_PORT}",
        "controller_callback": f"{args.controller}:{CALLBACK_PORT}",
    }), flush=True)
    server.serve_forever()


def run_controller(args):
    workers = [x.strip() for x in args.workers.split(",") if x.strip()]
    if len(workers) != 3:
        raise SystemExit("expected exactly three worker addresses for the four-guest test")
    state = CallbackState(len(workers))
    callback_server = CallbackServer((CALLBACK_HOST, CALLBACK_PORT), state)
    callback_thread = threading.Thread(target=callback_server.serve_forever, daemon=True)
    callback_thread.start()

    payload_size = args.payload_mib * 1024 * 1024
    rounds = args.rounds
    started = time.perf_counter()

    def dispatch(index: int, host: str):
        payload = bytes(((offset * 31 + index * 17) & 0xFF) for offset in range(payload_size))
        task_id = f"matrixflow-task-{index}"
        request = {
            "task_id": task_id,
            "rounds": rounds,
            "payload_b64": base64.b64encode(payload).decode("ascii"),
        }
        with socket.create_connection((host, WORKER_PORT), timeout=30) as conn:
            conn.settimeout(90)
            conn.sendall((json.dumps(request) + "\n").encode())
            raw = conn.makefile("rb").readline(MAX_LINE)
        response = json.loads(raw)
        expected = calculate(payload, rounds)
        expected_worker = f"worker-{index}"
        passed = (
            response.get("task_id") == task_id
            and response.get("worker_id") == expected_worker
            and response.get("payload_bytes") == payload_size
            and response.get("input_sha256") == expected[0]
            and response.get("work_digest") == expected[1]
            and response.get("byte_sum") == expected[2]
        )
        return {
            "host": host,
            "expected_worker": expected_worker,
            "response": response,
            "local_checksum_validation": passed,
        }

    results = []
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(dispatch, i + 1, host) for i, host in enumerate(workers)]
            for future in as_completed(futures):
                results.append(future.result())

        if not state.event.wait(45):
            raise RuntimeError(f"timed out waiting for worker callbacks; received={list(state.receipts)}")

        receipts = state.receipts
        for item in results:
            worker_id = item["expected_worker"]
            item["callback_received"] = worker_id in receipts
            item["callback_matches_response"] = receipts.get(worker_id) == item["response"]

        elapsed = time.perf_counter() - started
        passed = all(
            item["local_checksum_validation"]
            and item["callback_received"]
            and item["callback_matches_response"]
            for item in results
        )
        report = {
            "test": "MatrixFlow four-guest KVM private-LAN cluster",
            "topology": {
                "controller": "10.203.0.10",
                "workers": workers,
                "private_lan": "10.203.0.0/24",
                "guest_count": 4,
                "guest_vcpus": 1,
                "guest_ram_mib": 1024,
            },
            "transport": "TCP over QEMU tap interfaces attached to Linux bridge",
            "directionality": "controller-to-worker task plus worker-to-controller callback",
            "payload_mib_per_worker": args.payload_mib,
            "hash_rounds_per_worker": rounds,
            "elapsed_seconds": round(elapsed, 6),
            "workers": sorted(results, key=lambda x: x["expected_worker"]),
            "callback_receipts": sorted(receipts),
            "passed": passed,
        }
        print(json.dumps(report, indent=2, sort_keys=True), flush=True)
        if not passed:
            raise SystemExit(1)
    finally:
        callback_server.shutdown()
        callback_server.server_close()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    worker = sub.add_parser("worker")
    worker.add_argument("--worker-id", required=True)
    worker.add_argument("--controller", required=True)
    controller = sub.add_parser("controller")
    controller.add_argument("--workers", required=True)
    controller.add_argument("--payload-mib", type=int, default=1)
    controller.add_argument("--rounds", type=int, default=32)
    args = parser.parse_args()
    if args.mode == "worker":
        run_worker(args)
    else:
        run_controller(args)


if __name__ == "__main__":
    main()
