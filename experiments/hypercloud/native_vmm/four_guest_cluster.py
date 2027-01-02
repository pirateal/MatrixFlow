#!/usr/bin/env python3
"""Run real MatrixFlow FP4 matrix-tile tasks across four KVM guests.

Node 0 is the controller. Nodes 1-3 run the existing MatrixFlow WorkerRuntime
and compute.fp4_vector kernel. Each worker sends a separate callback to node 0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import socketserver
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from worker import WorkerRuntime

CALLBACK_HOST = "0.0.0.0"
CALLBACK_PORT = 9200
WORKER_PORT = 9100
MAX_LINE = 65536
MATRIX_SIDE = 1024
TOTAL_CELLS = MATRIX_SIDE * MATRIX_SIDE


def independent_fp4_reference(length: int, seed: int) -> dict:
    """Independent controller-side reference for modular FP4 addition."""
    packed = bytearray((length + 1) // 2)
    total = carries = 0
    for i in range(length):
        a = (i * 17 + seed * 3 + (i >> 4)) & 15
        b = (i * 29 + seed * 7 + (i >> 3)) & 15
        value = (a + b) & 15
        carries += int(a + b > 15)
        total += value
        if i & 1:
            packed[i >> 1] |= value
        else:
            packed[i >> 1] = value << 4
    return {
        "operation": "add",
        "cells": length,
        "sha256": hashlib.sha256(packed).hexdigest(),
        "sum": total,
        "carry_count": carries,
        "packed_bytes": len(packed),
    }


class CallbackState:
    def __init__(self, expected: int):
        self.expected = expected
        self.receipts: dict[str, dict] = {}
        self.lock = threading.Lock()
        self.event = threading.Event()

    def add(self, item: dict) -> None:
        with self.lock:
            worker_id = item.get("worker_id")
            if worker_id in self.receipts:
                raise ValueError(f"duplicate callback from {worker_id}")
            self.receipts[worker_id] = item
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
        task = request["task"]
        result = self.server.runtime.execute(task)
        result["worker_id"] = self.server.worker_id
        self.wfile.write((json.dumps(result, sort_keys=True) + "\n").encode())

        callback = (json.dumps(result, sort_keys=True) + "\n").encode()
        last_error = None
        for _ in range(20):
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
        self.runtime = WorkerRuntime(worker_id)
        super().__init__(address, WorkerHandler)


def run_worker(args):
    server = WorkerServer(("0.0.0.0", WORKER_PORT), args.worker_id, args.controller)
    print(json.dumps({
        "event": "matrixflow_worker_ready",
        "worker_id": args.worker_id,
        "capabilities": server.runtime.capabilities,
        "listen": f"0.0.0.0:{WORKER_PORT}",
        "controller_callback": f"{args.controller}:{CALLBACK_PORT}",
    }), flush=True)
    server.serve_forever()


def run_controller(args):
    workers = [x.strip() for x in args.workers.split(",") if x.strip()]
    if len(workers) != 3:
        raise SystemExit("expected exactly three worker addresses for the four-guest test")

    # Three contiguous row bands cover the 1024x1024 logical matrix exactly.
    row_counts = (341, 341, 342)
    assert sum(row_counts) == MATRIX_SIDE
    tasks = []
    row_start = 0
    for index, rows in enumerate(row_counts, start=1):
        seed = 1700 + index
        length = rows * MATRIX_SIDE
        tasks.append({
            "task_id": f"matrixflow-fp4-tile-{index}",
            "protocol_version": 1,
            "capability": "compute.fp4_vector",
            "payload": {"length": length, "seed": seed, "operation": "add"},
            "tile": {"row_start": row_start, "rows": rows, "columns": MATRIX_SIDE},
        })
        row_start += rows

    # Serial baseline: same existing worker kernel and exact same three tile tasks,
    # executed sequentially on the controller guest. This is a one-vCPU guest
    # baseline on the same shared host, not a dedicated-hardware comparison.
    serial_runtime = WorkerRuntime("serial-reference")
    serial_started = time.perf_counter()
    serial_results = [serial_runtime.execute(task) for task in tasks]
    serial_seconds = time.perf_counter() - serial_started
    serial_passed = all(
        result.get("status") == "success"
        and result.get("output") == independent_fp4_reference(
            task["payload"]["length"], task["payload"]["seed"]
        )
        for task, result in zip(tasks, serial_results)
    )

    state = CallbackState(len(workers))
    callback_server = CallbackServer((CALLBACK_HOST, CALLBACK_PORT), state)
    threading.Thread(target=callback_server.serve_forever, daemon=True).start()
    started = time.perf_counter()

    def dispatch(index: int, host: str):
        task = tasks[index]
        request = {"task": task}
        with socket.create_connection((host, WORKER_PORT), timeout=30) as conn:
            conn.settimeout(120)
            conn.sendall((json.dumps(request, separators=(",", ":")) + "\n").encode())
            raw = conn.makefile("rb").readline(MAX_LINE)
        response = json.loads(raw)
        expected_worker = f"worker-{index + 1}"
        expected_output = independent_fp4_reference(
            task["payload"]["length"], task["payload"]["seed"]
        )
        passed = (
            response.get("task_id") == task["task_id"]
            and response.get("worker_id") == expected_worker
            and response.get("status") == "success"
            and response.get("output") == expected_output
        )
        return {
            "host": host,
            "worker_id": expected_worker,
            "tile": task["tile"],
            "task": task,
            "response": response,
            "reference_output": expected_output,
            "reference_match": passed,
        }

    results = []
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            futures = [pool.submit(dispatch, i, host) for i, host in enumerate(workers)]
            for future in as_completed(futures):
                results.append(future.result())

        if not state.event.wait(45):
            raise RuntimeError(f"timed out waiting for worker callbacks; received={list(state.receipts)}")

        receipts = state.receipts
        for item in results:
            worker_id = item["worker_id"]
            item["callback_received"] = worker_id in receipts
            item["callback_matches_response"] = receipts.get(worker_id) == item["response"]

        ordered = sorted(results, key=lambda x: x["tile"]["row_start"])
        total_cells = sum(x["response"].get("output", {}).get("cells", 0) for x in ordered)
        total_sum = sum(x["response"].get("output", {}).get("sum", 0) for x in ordered)
        total_carries = sum(x["response"].get("output", {}).get("carry_count", 0) for x in ordered)
        manifest = [
            {
                "worker_id": x["worker_id"],
                "row_start": x["tile"]["row_start"],
                "rows": x["tile"]["rows"],
                "columns": x["tile"]["columns"],
                "cells": x["response"]["output"]["cells"],
                "sha256": x["response"]["output"]["sha256"],
            }
            for x in ordered
        ]
        combined_digest = hashlib.sha256(
            json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        elapsed = time.perf_counter() - started
        distributed_kernel_critical_path = max(
            (x["response"].get("compute_seconds", 0.0) for x in ordered),
            default=0.0,
        )
        kernel_speedup = (
            round(serial_seconds / distributed_kernel_critical_path, 3)
            if distributed_kernel_critical_path > 0 else None
        )
        serial_outputs_match_workers = all(
            serial.get("output") == item["response"].get("output")
            for serial, item in zip(serial_results, ordered)
        )
        passed = (
            serial_passed
            and serial_outputs_match_workers
            and total_cells == TOTAL_CELLS
            and sum(x["tile"]["rows"] for x in ordered) == MATRIX_SIDE
            and all(
                x["reference_match"]
                and x["callback_received"]
                and x["callback_matches_response"]
                for x in ordered
            )
        )
        report = {
            "test": "MatrixFlow distributed FP4 matrix-tile addition across four KVM guests",
            "matrix": {"rows": MATRIX_SIDE, "columns": MATRIX_SIDE, "fp4_cells": TOTAL_CELLS},
            "operation": "elementwise modular FP4 addition (4-bit result, carry counted separately)",
            "topology": {
                "controller": "10.203.0.10",
                "workers": workers,
                "private_lan": "10.203.0.0/24",
                "guest_count": 4,
                "guest_vcpus": 1,
                "guest_ram_mib": 1024,
            },
            "runtime": "experiments/hardware_pool/worker.py + compute_benchmarks.py",
            "transport": "TCP over QEMU TAP interfaces attached to Linux bridge",
            "directionality": "controller-to-worker task plus worker-to-controller callback",
            "worker_count": len(results),
            "total_fp4_cells": total_cells,
            "aggregate_sum": total_sum,
            "aggregate_carry_count": total_carries,
            "combined_tile_manifest_sha256": combined_digest,
            "elapsed_seconds": round(elapsed, 6),
            "serial_baseline": {
                "guest": "controller guest, 1 vCPU",
                "same_kernel_sequential_execution_seconds": round(serial_seconds, 6),
                "all_three_tile_outputs_match_distributed": serial_outputs_match_workers,
                "reference_validation_passed": serial_passed,
            },
            "distributed_compute": {
                "slowest_worker_kernel_seconds": round(distributed_kernel_critical_path, 6),
                "kernel_only_speedup_vs_serial": kernel_speedup,
                "speedup_scope": "kernel execution only; excludes guest/network/controller overhead and is not a physical-server benchmark",
            },
            "tiles": [
                {
                    "worker_id": x["worker_id"],
                    "tile": x["tile"],
                    "compute_seconds": x["response"].get("compute_seconds"),
                    "work_units": x["response"].get("work_units"),
                    "sha256": x["response"].get("output", {}).get("sha256"),
                    "reference_match": x["reference_match"],
                    "callback_received": x["callback_received"],
                    "callback_matches_response": x["callback_matches_response"],
                }
                for x in ordered
            ],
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
    args = parser.parse_args()
    if args.mode == "worker":
        run_worker(args)
    else:
        run_controller(args)


if __name__ == "__main__":
    main()
