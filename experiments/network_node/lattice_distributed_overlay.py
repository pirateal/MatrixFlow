#!/usr/bin/env python3
"""Bounded pair-cube RPC for MatrixFlow's authenticated four-worker overlay."""
import hashlib
import json
import socketserver
import time

WORKERS = ("worker-01", "worker-02", "worker-03", "worker-04")
PAIR_BY_WORKER = {worker: index for index, worker in enumerate(WORKERS)}
BASIS = tuple(
    int.from_bytes(hashlib.sha256(("matrixflow-lattice-basis-v1:%d" % i).encode()).digest()[:8], "big")
    for i in range(8)
)
MAX_LINE = 4096


def _recv_line(sock):
    data = bytearray()
    while len(data) <= MAX_LINE:
        chunk = sock.recv(1)
        if not chunk:
            if data:
                raise ConnectionError("truncated lattice RPC frame")
            raise EOFError
        if chunk == b"\n":
            return bytes(data)
        data.extend(chunk)
    raise ValueError("lattice RPC frame exceeds limit")


def _send_json(sock, value):
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode() + b"\n"
    if len(payload) > MAX_LINE:
        raise ValueError("lattice RPC frame exceeds limit")
    sock.sendall(payload)
    return len(payload)


def pair_value(selector, pair_index):
    if type(selector) is not int or not 0 <= selector <= 255:
        raise ValueError("selector must be an unsigned byte")
    if type(pair_index) is not int or not 0 <= pair_index < 4:
        raise ValueError("pair index must be in 0..3")
    value = 0
    for offset in range(2):
        bit = pair_index * 2 + offset
        if selector & (1 << bit):
            value ^= BASIS[bit]
    return value


def reference_value(selector):
    result = 0
    for pair_index in range(4):
        result ^= pair_value(selector, pair_index)
    return result


class _PairHandler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(60)
        expected_pair = PAIR_BY_WORKER[self.server.worker_id]
        while True:
            try:
                raw = _recv_line(self.request)
            except (EOFError, OSError, TimeoutError, ConnectionError):
                return
            try:
                request = json.loads(raw.decode("utf-8"))
                if not isinstance(request, dict) or set(request) != {
                    "op", "task_id", "selector", "pair_index"
                }:
                    raise ValueError("invalid lattice request schema")
                if (request["op"] != "lattice_pair" or type(request["pair_index"]) is not int or
                        request["pair_index"] != expected_pair):
                    raise PermissionError("pair-cube request is not authorized for this worker")
                task_id = request["task_id"]
                if not isinstance(task_id, str) or not task_id or len(task_id) > 96:
                    raise ValueError("invalid lattice task ID")
                value = pair_value(request["selector"], expected_pair).to_bytes(8, "big")
                response = {
                    "task_id": task_id, "pair_index": expected_pair,
                    "value": value.hex(), "sha256": hashlib.sha256(value).hexdigest(),
                }
            except Exception as exc:
                response = {"error": type(exc).__name__, "detail": str(exc)[:160]}
            try:
                _send_json(self.request, response)
            except OSError:
                return


class LatticeShardServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, worker_id):
        if worker_id not in WORKERS:
            raise ValueError("lattice service worker is not in fixed registry")
        self.worker_id = worker_id
        super().__init__(address, _PairHandler)


def _request_on_stream(worker_id, selector, task_id, stream):
    pair_index = PAIR_BY_WORKER[worker_id]
    sent = _send_json(stream, {
        "op": "lattice_pair", "task_id": task_id,
        "selector": selector, "pair_index": pair_index,
    })
    raw = _recv_line(stream)
    response = json.loads(raw.decode("utf-8"))
    if response.get("task_id") != task_id or response.get("pair_index") != pair_index:
        raise ValueError("lattice response identity mismatch")
    if "error" in response:
        raise RuntimeError("lattice worker rejected request: " + response["detail"])
    payload = bytes.fromhex(response["value"])
    if len(payload) != 8 or hashlib.sha256(payload).hexdigest() != response.get("sha256"):
        raise ValueError("lattice response integrity failure")
    return int.from_bytes(payload, "big"), sent, len(raw) + 1


def run_distributed_lattice(local_worker, remote_stream_openers, *, report_path=None, timeout=30):
    """Run 256 selectors over three persistent authenticated remote Mux streams."""
    if local_worker != "worker-01" or set(remote_stream_openers) != set(WORKERS[1:]):
        raise ValueError("lattice run requires worker-01 and authenticated openers for workers 02-04")
    started = time.perf_counter()
    streams, results = {}, []
    request_bytes = response_bytes = 0
    worker_stats = {
        worker: {"request_bytes": 0, "response_bytes": 0, "rpc_calls": 0}
        for worker in WORKERS
    }
    try:
        for worker, opener in remote_stream_openers.items():
            streams[worker] = opener(timeout)
            streams[worker].settimeout(timeout)
        for selector in range(256):
            partials = {0: pair_value(selector, 0)}
            for worker in WORKERS[1:]:
                pair_index = PAIR_BY_WORKER[worker]
                value, sent, received = _request_on_stream(
                    worker, selector, "lattice-%03d-pair-%d" % (selector, pair_index),
                    streams[worker],
                )
                partials[pair_index] = value
                request_bytes += sent
                response_bytes += received
                stats = worker_stats[worker]
                stats["request_bytes"] += sent
                stats["response_bytes"] += received
                stats["rpc_calls"] += 1
            actual = partials[0] ^ partials[1] ^ partials[2] ^ partials[3]
            if actual != reference_value(selector):
                raise AssertionError("distributed lattice mismatch at selector %d" % selector)
            results.append({"selector": selector, "value": "%016x" % actual})
    finally:
        for stream in streams.values():
            try:
                stream.close()
            except OSError:
                pass
    report = {
        "schema": "matrixflow-distributed-lattice-v1", "status": "PASS",
        "transport": "authenticated-controller-proxied-MuxTunnel",
        "worker_ids": list(WORKERS), "request_count": 256,
        "remote_pair_rpc_count": 768, "mux_streams_opened": 3,
        "unique_outputs": len({item["value"] for item in results}),
        "shared_basis_bytes": 64, "request_bytes": request_bytes,
        "response_bytes": response_bytes, "wire_bytes_total": request_bytes + response_bytes,
        "worker_wire_bytes": worker_stats, "elapsed_seconds": time.perf_counter() - started,
        "all_exact": len(results) == 256, "results": results,
    }
    if report_path:
        from pathlib import Path
        path = Path(report_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report
