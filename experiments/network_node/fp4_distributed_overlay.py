#!/usr/bin/env python3
"""Distributed FP4 LUT2/ALU shards over authenticated MatrixFlow Mux streams."""
import concurrent.futures
import ctypes
import hashlib
import json
import math
import socket
import socketserver
import threading
import time
from pathlib import Path

MAX_LANES = 1_048_576
MAX_REPETITIONS = 4096
RPC_PORT = 24003
SEED = 0x4D465034
WORKING_SETS = (4096, 16384, 65536, 262144, 1048576, 4194304)
MODES = ("lut2", "alu4")
_SESSION_LOCAL = threading.local()
_SESSIONS = set()
_SESSIONS_LOCK = threading.Lock()


def _plan_fp4_shards(lanes, workers, slots_per_worker):
    """Partition work into a fixed shard count, independent of worker count.

    The maximum four-worker cohort defines the partition count. With fewer
    workers, each worker receives more shards and executes them through the
    same per-worker slot limit. This keeps scheduler and reassembly task counts
    matched in 1/2/4-worker comparisons.
    """
    if type(lanes) is not int or not 1 <= lanes <= MAX_LANES:
        raise ValueError("FP4 lane count is outside the bounded lane space")
    if not isinstance(workers, (list, tuple)) or len(workers) not in (1, 2, 4):
        raise ValueError("FP4 plan requires 1, 2 or 4 selected workers")
    if len(set(workers)) != len(workers) or any(
            not isinstance(worker, str) or not worker for worker in workers):
        raise ValueError("FP4 worker names must be unique non-empty strings")
    if type(slots_per_worker) is not int or not 1 <= slots_per_worker <= 4:
        raise ValueError("slots_per_worker must be in 1..4")
    shard_total = 4 * slots_per_worker
    quotient, remainder = divmod(lanes, shard_total)
    cursor = 0
    plan = []
    for shard_index in range(shard_total):
        count = quotient + (1 if shard_index < remainder else 0)
        worker = workers[shard_index % len(workers)]
        plan.append((worker, shard_index, cursor, count))
        cursor += count
    if cursor != lanes or any(item[3] <= 0 for item in plan):
        raise AssertionError("FP4 shard plan does not cover the input exactly")
    return plan


def _recv_line(sock, maximum=8192):
    data = bytearray()
    while len(data) <= maximum:
        part = sock.recv(1)
        if not part:
            raise ConnectionError("FP4 peer closed before response header")
        if part == b"\n":
            return bytes(data)
        data.extend(part)
    raise ValueError("FP4 RPC header exceeds its size limit")


def _recv_exact(sock, size):
    if type(size) is not int or size < 0 or size > 2 * MAX_LANES:
        raise ValueError("FP4 RPC payload length is outside the quota")
    data = bytearray()
    while len(data) < size:
        part = sock.recv(min(65536, size - len(data)))
        if not part:
            raise ConnectionError("FP4 peer closed during result payload")
        data.extend(part)
    return bytes(data)


class FP4Kernel:
    """ctypes binding to the existing C FP4 logic fabric implementation."""

    def __init__(self, library_path):
        path = Path(library_path)
        if not path.is_file():
            raise FileNotFoundError("FP4 shared library not found: " + str(path))
        self.library = ctypes.CDLL(str(path.resolve()))
        self.compute_function = self.library.matrixflow_fp4_compute_shard
        byte_pointer = ctypes.POINTER(ctypes.c_uint8)
        self.compute_function.argtypes = [
            ctypes.c_uint64, ctypes.c_size_t, ctypes.c_uint32,
            ctypes.c_uint, ctypes.c_uint, byte_pointer,
            ctypes.POINTER(ctypes.c_double),
        ]
        self.compute_function.restype = ctypes.c_int

    @staticmethod
    def output_length(count, mode):
        if mode not in MODES:
            raise ValueError("unsupported FP4 mode")
        return count * (2 if mode == "lut2" else 1)

    def compute(self, start, count, seed, repetitions, mode):
        if (type(start) is not int or start < 0 or
                type(count) is not int or not 1 <= count <= MAX_LANES or
                start + count > MAX_LANES):
            raise ValueError("FP4 shard range is outside the bounded lane space")
        if type(seed) is not int or not 0 <= seed <= 0xffffffff:
            raise ValueError("FP4 seed must be an unsigned 32-bit integer")
        if (type(repetitions) is not int or
                not 1 <= repetitions <= MAX_REPETITIONS):
            raise ValueError("FP4 repetitions are outside the bounded range")
        if mode not in MODES:
            raise ValueError("unsupported FP4 execution mode")
        mode_id = 0 if mode == "lut2" else 1
        size = self.output_length(count, mode)
        output = (ctypes.c_uint8 * size)()
        elapsed = ctypes.c_double()
        result = self.compute_function(
            start, count, seed, repetitions, mode_id, output,
            ctypes.byref(elapsed),
        )
        if result != 0:
            raise RuntimeError("C FP4 shard kernel rejected request: %d" % result)
        if not math.isfinite(elapsed.value) or elapsed.value < 0:
            raise RuntimeError("C FP4 shard kernel returned invalid timing")
        return bytes(output), elapsed.value


class _FP4ShardHandler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(180)
        while True:
            try:
                line = _recv_line(self.request)
            except (ConnectionError, OSError, TimeoutError):
                return
            try:
                request = json.loads(line.decode("utf-8"))
                if not isinstance(request, dict) or request.get("op") != "fp4_shard":
                    raise PermissionError("unsupported FP4 RPC operation")
                task_id = request.get("task_id")
                if not isinstance(task_id, str) or not task_id or len(task_id) > 96:
                    raise ValueError("invalid FP4 task ID")
                start = request.get("start")
                count = request.get("count")
                seed = request.get("seed")
                repetitions = request.get("repetitions")
                mode = request.get("mode")
                payload, compute_seconds = self.server.kernel.compute(
                    start, count, seed, repetitions, mode
                )
                response = {
                    "status": "ok",
                    "worker_id": self.server.worker_id,
                    "task_id": task_id,
                    "mode": mode,
                    "start": start,
                    "count": count,
                    "payload_length": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest(),
                    "compute_seconds": round(compute_seconds, 9),
                }
                self.request.sendall(
                    json.dumps(response, sort_keys=True, separators=(",", ":")).encode()
                    + b"\n" + payload
                )
                print("FP4_SHARD_SERVED " + json.dumps({
                    "worker": self.server.worker_id,
                    "task_id": task_id,
                    "mode": mode,
                    "start": start,
                    "count": count,
                    "payload_bytes": len(payload),
                    "compute_seconds": round(compute_seconds, 9),
                    "sha256": response["sha256"],
                }, sort_keys=True), flush=True)
            except Exception as exc:
                try:
                    self.request.sendall(json.dumps({
                        "status": "error",
                        "error": type(exc).__name__,
                        "detail": str(exc)[:240],
                    }, sort_keys=True).encode() + b"\n")
                except OSError:
                    pass
                return


class FP4ShardServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, worker_id, library_path):
        if worker_id not in ("worker-01", "worker-02", "worker-03", "worker-04"):
            raise ValueError("FP4 service worker is not in the fixed registry")
        self.worker_id = worker_id
        self.kernel = FP4Kernel(library_path)
        super().__init__(address, _FP4ShardHandler)


def _rpc_session(worker_id, timeout, stream_opener):
    sessions = getattr(_SESSION_LOCAL, "sessions", None)
    if sessions is None:
        sessions = {}
        _SESSION_LOCAL.sessions = sessions
    sock = sessions.get(worker_id)
    if sock is not None and sock.fileno() >= 0:
        return sock, True
    if sock is not None:
        sessions.pop(worker_id, None)
    sock = stream_opener(timeout)
    if not isinstance(sock, socket.socket):
        raise TypeError("FP4 stream opener must return a socket")
    sock.settimeout(timeout)
    sessions[worker_id] = sock
    with _SESSIONS_LOCK:
        _SESSIONS.add(sock)
    return sock, False


def _close_rpc_sessions():
    with _SESSIONS_LOCK:
        sessions = list(_SESSIONS)
        _SESSIONS.clear()
    for sock in sessions:
        try:
            sock.close()
        except OSError:
            pass


def _discard_rpc_session(worker_id):
    sessions = getattr(_SESSION_LOCAL, "sessions", {})
    broken = sessions.pop(worker_id, None)
    if broken is not None:
        with _SESSIONS_LOCK:
            _SESSIONS.discard(broken)
        try:
            broken.close()
        except OSError:
            pass


def request_fp4_shard(worker_id, task, stream_opener, timeout=180):
    """Send a deterministic shard over a reusable stream; reconnect once on I/O loss.

    The kernel is deterministic and stateless, so replaying a task after a lost
    response cannot mutate worker state. Protocol and integrity failures are
    not retried.
    """
    if not callable(stream_opener):
        raise TypeError("FP4 remote shard requires an authenticated stream opener")
    request = {
        "op": "fp4_shard",
        "task_id": task["task_id"],
        "mode": task["mode"],
        "start": task["start"],
        "count": task["count"],
        "seed": task["seed"],
        "repetitions": task["repetitions"],
    }
    encoded = json.dumps(request, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    for attempt in range(2):
        sock, reused = _rpc_session(worker_id, timeout, stream_opener)
        try:
            sock.sendall(encoded)
            response_line = _recv_line(sock)
            response = json.loads(response_line.decode("utf-8"))
            if response.get("status") != "ok":
                raise RuntimeError("FP4 worker rejected shard: " + str(response))
            for key, expected in (
                ("worker_id", worker_id),
                ("task_id", task["task_id"]),
                ("mode", task["mode"]),
                ("start", task["start"]),
                ("count", task["count"]),
            ):
                if response.get(key) != expected:
                    raise PermissionError("FP4 response " + key + " does not match request")
            expected_length = FP4Kernel.output_length(task["count"], task["mode"])
            if response.get("payload_length") != expected_length:
                raise ValueError("FP4 response payload length does not match its shard")
            payload = _recv_exact(sock, expected_length)
            digest = hashlib.sha256(payload).hexdigest()
            if digest != response.get("sha256"):
                raise ValueError("FP4 result SHA-256 verification failed")
            return {
                "worker": worker_id,
                "task_id": task["task_id"],
                "start": task["start"],
                "count": task["count"],
                "payload": payload,
                "sha256": digest,
                "compute_seconds": float(response["compute_seconds"]),
                "wire_bytes": len(encoded) + len(response_line) + 1 + len(payload),
                "connection_reused": reused,
                "reconnect_attempts": attempt,
            }
        except (ConnectionError, OSError, TimeoutError):
            _discard_rpc_session(worker_id)
            if attempt == 0:
                continue
            raise
    raise ConnectionError("FP4 RPC reconnect exhausted")

def run_distributed_fp4(local_worker, remote_workers, remote_stream_openers,
                        library_path, *, slots_per_worker=4, timeout=180,
                        working_sets=WORKING_SETS, worker_counts=(1, 2, 4),
                        modes=MODES, work_scales=(1, 4, 16),
                        report_path="reports/fp4-distributed-overlay.json"):
    """Compare distributed workers to a matched one-worker, four-slot full path."""
    remotes = list(remote_workers)
    nodes = [local_worker] + remotes
    if local_worker != "worker-01" or nodes != [
        "worker-01", "worker-02", "worker-03", "worker-04"
    ]:
        raise ValueError("FP4 run requires the fixed ordered four-worker registry")
    if set(remote_stream_openers) != set(remotes):
        raise ValueError("one authenticated Mux stream opener is required per remote worker")
    if type(slots_per_worker) is not int or not 1 <= slots_per_worker <= 4:
        raise ValueError("slots_per_worker must be in 1..4")
    if any(count not in (1, 2, 4) for count in worker_counts):
        raise ValueError("worker counts must be selected from 1, 2, and 4")
    if (not work_scales or any(type(scale) is not int or not 1 <= scale <= 16
                               for scale in work_scales) or
            len(set(work_scales)) != len(work_scales)):
        raise ValueError("work_scales must be distinct integers in 1..16")

    kernel = FP4Kernel(library_path)
    executors = {
        node: concurrent.futures.ThreadPoolExecutor(
            max_workers=slots_per_worker, thread_name_prefix="fp4-" + node
        )
        for node in nodes
    }
    cases = []
    try:
        for mode in modes:
            if mode not in MODES:
                raise ValueError("unsupported FP4 mode: " + str(mode))
            for logical_bytes in working_sets:
                if type(logical_bytes) is not int or logical_bytes not in WORKING_SETS:
                    raise ValueError("unsupported FP4 working-set size")
                lanes = logical_bytes // 4
                base_repetitions = max(1, (4 * 1024 * 1024) // logical_bytes)
                seed = SEED
                output_scale = 2 if mode == "lut2" else 1

                for requested_scale in work_scales:
                    # Keep every request inside the C ABI's 4096-repeat quota.
                    # Small working sets therefore record their actual operation
                    # count rather than pretending they reached the requested scale.
                    repetitions = min(MAX_REPETITIONS,
                                      base_repetitions * requested_scale)
                    effective_scale = repetitions / base_repetitions
                    work_operations = lanes * repetitions
                    reference_payload, serial_kernel_seconds = kernel.compute(
                        0, lanes, seed, repetitions, mode
                    )
                    reference_sha = hashlib.sha256(reference_payload).hexdigest()

                    for worker_count in worker_counts:
                        selected = nodes[:worker_count]
                        shard_plan = _plan_fp4_shards(
                            lanes, selected, slots_per_worker
                        )
                        shard_total = len(shard_plan)
                        assignments = []
                        for worker, shard_index, start, count in shard_plan:
                            task = {
                                "task_id": "%s-%dB-x%d-w%d-s%d" % (
                                    mode, logical_bytes, requested_scale,
                                    worker_count, shard_index
                                ),
                                "mode": mode,
                                "start": start,
                                "count": count,
                                "seed": seed,
                                "repetitions": repetitions,
                            }
                            assignments.append((worker, task))

                        started = time.perf_counter()
                        futures = {}
                        for worker, task in assignments:
                            if worker == local_worker:
                                def local_compute(item=task):
                                    payload, elapsed = kernel.compute(
                                        item["start"], item["count"], item["seed"],
                                        item["repetitions"], item["mode"]
                                    )
                                    return {
                                        "worker": local_worker,
                                        "task_id": item["task_id"],
                                        "start": item["start"],
                                        "count": item["count"],
                                        "payload": payload,
                                        "sha256": hashlib.sha256(payload).hexdigest(),
                                        "compute_seconds": elapsed,
                                        "wire_bytes": 0,
                                        "connection_reused": True,
                                        "reconnect_attempts": 0,
                                    }
                                future = executors[worker].submit(local_compute)
                            else:
                                future = executors[worker].submit(
                                    request_fp4_shard, worker, task,
                                    remote_stream_openers[worker], timeout
                                )
                            futures[future] = (worker, task)

                        outputs = {}
                        worker_stats = {
                            node: {
                                "worker": node, "shards": 0, "lanes": 0,
                                "compute_seconds": 0.0, "rpc_calls": 0,
                                "wire_bytes": 0, "new_sessions": 0,
                                "reused_sessions": 0, "reconnect_attempts": 0,
                            }
                            for node in selected
                        }
                        for future in concurrent.futures.as_completed(futures):
                            worker, task = futures[future]
                            result = future.result()
                            payload = result["payload"]
                            expected_length = task["count"] * output_scale
                            if len(payload) != expected_length:
                                raise ValueError("FP4 worker returned an incorrectly sized shard")
                            if hashlib.sha256(payload).hexdigest() != result["sha256"]:
                                raise ValueError("FP4 worker shard digest changed after receipt")
                            outputs[task["task_id"]] = (task, result)
                            stats = worker_stats[worker]
                            stats["shards"] += 1
                            stats["lanes"] += task["count"]
                            stats["compute_seconds"] += result["compute_seconds"]
                            stats["wire_bytes"] += result["wire_bytes"]
                            stats["reconnect_attempts"] += result.get("reconnect_attempts", 0)
                            if worker != local_worker:
                                stats["rpc_calls"] += 1
                                stats["reused_sessions" if result["connection_reused"]
                                       else "new_sessions"] += 1

                        if len(outputs) != shard_total:
                            raise AssertionError("FP4 run returned an incomplete shard set")
                        assembled = bytearray(len(reference_payload))
                        shard_hashes = {}
                        for task_id, (task, result) in outputs.items():
                            begin = task["start"] * output_scale
                            end = begin + len(result["payload"])
                            assembled[begin:end] = result["payload"]
                            shard_hashes[task_id] = result["sha256"]
                        actual_payload = bytes(assembled)
                        actual_sha = hashlib.sha256(actual_payload).hexdigest()
                        if actual_payload != reference_payload or actual_sha != reference_sha:
                            raise AssertionError(
                                "distributed FP4 output differs from single-runner C reference"
                            )
                        # Include scheduling, transport, response checks, reassembly,
                        # and final digest verification in the application-path metric.
                        full_path_seconds = time.perf_counter() - started
                        reports = []
                        for node in selected:
                            item = worker_stats[node]
                            item["compute_seconds"] = round(item["compute_seconds"], 9)
                            reports.append(item)
                        case = {
                            "status": "PASS",
                            "mode": mode,
                            "working_set_bytes": logical_bytes,
                            "working_set_label": "%d KiB" % (logical_bytes // 1024),
                            "requested_work_scale": requested_scale,
                            "effective_work_scale": effective_scale,
                            "lanes": lanes,
                            "repetitions": repetitions,
                            "work_operations": work_operations,
                            "worker_count": worker_count,
                            "slots_per_worker": slots_per_worker,
                            "shard_count": shard_total,
                            "serial_kernel_seconds": serial_kernel_seconds,
                            "full_path_seconds": full_path_seconds,
                            "lane_ops_per_second": (
                                work_operations / full_path_seconds
                                if full_path_seconds > 0 else 0.0
                            ),
                            "output_bytes": len(actual_payload),
                            "sha256": actual_sha,
                            "reference_sha256": reference_sha,
                            "shard_sha256": shard_hashes,
                            "workers": reports,
                        }
                        cases.append(case)
                        print("MATRIXFLOW_DISTRIBUTED_FP4_CASE " + json.dumps(
                            case, sort_keys=True
                        ), flush=True)
    finally:
        for executor in executors.values():
            executor.shutdown(wait=True, cancel_futures=True)
        _close_rpc_sessions()

    # The worker_count=1 case is the matched local baseline: same C code,
    # repetition count, four execution slots, sharding, assembly and hash checks.
    baselines = {
        (item["mode"], item["working_set_bytes"], item["requested_work_scale"]):
            item["full_path_seconds"]
        for item in cases if item["worker_count"] == 1
    }
    for item in cases:
        key = (item["mode"], item["working_set_bytes"], item["requested_work_scale"])
        baseline = baselines.get(key)
        if baseline is None or baseline <= 0:
            raise AssertionError("matched one-worker FP4 baseline is missing")
        item["single_worker_full_path_seconds"] = baseline
        item["speedup_vs_single_worker_full_path"] = (
            baseline / item["full_path_seconds"]
            if item["full_path_seconds"] > 0 else 0.0
        )

    report = {
        "schema": "matrixflow-distributed-fp4-v2",
        "status": "PASS",
        "transport": "authenticated-controller-proxied-MuxTunnel",
        "workers": nodes,
        "slots_per_worker": slots_per_worker,
        "modes": list(modes),
        "working_sets": list(working_sets),
        "worker_counts": list(worker_counts),
        "work_scales": list(work_scales),
        "case_count": len(cases),
        "all_hashes_match": all(
            item["status"] == "PASS" and item["sha256"] == item["reference_sha256"]
            for item in cases
        ),
        "performance_comparison": (
            "distributed full path versus matched one-worker full path; "
            "serial_kernel_seconds is reported separately"
        ),
        "cases": cases,
    }
    expected_cases = (len(modes) * len(working_sets) *
                      len(work_scales) * len(worker_counts))
    if len(cases) != expected_cases:
        raise AssertionError("FP4 benchmark matrix is incomplete")
    if not report["all_hashes_match"]:
        raise AssertionError("FP4 benchmark matrix contains a hash mismatch")
    if report_path:
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
    print("MATRIXFLOW_DISTRIBUTED_FP4_PASS " + json.dumps({
        "case_count": report["case_count"],
        "all_hashes_match": report["all_hashes_match"],
        "work_scales": report["work_scales"],
        "transport": report["transport"],
    }, sort_keys=True), flush=True)
    return report

# The shard service is exposed only through the authenticated worker Mux allowlist.
