#!/usr/bin/env python3
"""S60 typed-graph task exchange over MatrixFlow's existing authenticated Mux fabric."""
from __future__ import annotations

import hashlib
import json
import os
import socket
import socketserver
import struct
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from kernel_registry import KernelRegistry
from mapping_contract import MappingRegistry
from s60_integer_mapping import MAPPING_ID, make_unsigned_integer_s60_mapping_registry
from s60_unsigned_add import decode_integer, encode_integer
from s60_unsigned_add_adapter import execute_s60_add_invocation
from typed_kernel_graph import (
    GraphEdge, GraphNode, TypedKernelGraph, deserialize_graph,
    execute_graph, serialize_graph,
)
from reverse_tcp_bridge import (
    BridgeController, connect_websocket_retry, token_proof, send_frame, recv_frame,
)
from secure_tls_stream import TLSByteStream, certificate_sha256
from tcp_mux import MuxTunnel
from virtual_port_map import VirtualPortRegistry

WORKERS = ("s60-graph-worker-a", "s60-graph-worker-b")
SERVICE = "typed-s60-graph"
VPORT = 19421
MAX_FRAME = 65536
DOMAIN = "unsigned-base60-positional-digits"
UINT_DOMAIN = "canonical-unsigned-big-endian-integer-bytes"
ROOT = Path(__file__).resolve().parent


def make_graph() -> TypedKernelGraph:
    return TypedKernelGraph(
        "s60-add-roundtrip-graph-v1",
        (
            GraphNode("left", "input", {}, {"value": DOMAIN}),
            GraphNode("right", "input", {}, {"value": DOMAIN}),
            GraphNode("add", "kernel", {"left": DOMAIN, "right": DOMAIN},
                      {"sum": DOMAIN}, kernel_id="matrixflow.s60.unsigned-positional-add"),
            GraphNode("decode", "mapping", {"value": DOMAIN}, {"value": UINT_DOMAIN},
                      mapping_id=MAPPING_ID, mapping_direction="inverse"),
            GraphNode("reencode", "mapping", {"value": UINT_DOMAIN}, {"value": DOMAIN},
                      mapping_id=MAPPING_ID, mapping_direction="forward"),
            GraphNode("result", "output", {"value": DOMAIN}, {}),
        ),
        (
            GraphEdge("left", "value", "add", "left"),
            GraphEdge("right", "value", "add", "right"),
            GraphEdge("add", "sum", "decode", "value"),
            GraphEdge("decode", "value", "reencode", "value"),
            GraphEdge("reencode", "value", "result", "value"),
        ),
    )


class GraphRuntime:
    """Worker-local explicit kernel/mapping registries; no remote code loading."""

    def __init__(self, worker_id: str):
        self.worker_id = worker_id
        descriptor = json.loads((ROOT / "s60_unsigned_add_descriptor.json").read_text())
        self.kernels = KernelRegistry()
        self.kernels.register(descriptor, execute_s60_add_invocation)
        self.mappings: MappingRegistry = make_unsigned_integer_s60_mapping_registry()
        self.graph = make_graph()
        self.graph_wire = serialize_graph(self.graph)

    def execute(self, request: dict) -> dict:
        started = time.time()
        task_id = request.get("task_id", "invalid-task")
        try:
            if set(request) != {"task_id", "protocol_version", "capability", "payload"}:
                raise ValueError("task envelope fields are invalid")
            if request["protocol_version"] != 1 or request["capability"] != "s60.typed_graph.execute":
                raise PermissionError("unsupported graph task protocol or capability")
            payload = request["payload"]
            if not isinstance(payload, dict) or set(payload) != {"graph_json", "left_hex", "right_hex"}:
                raise ValueError("graph task payload fields are invalid")
            graph_text = payload["graph_json"]
            if not isinstance(graph_text, str) or len(graph_text.encode("utf-8")) > MAX_FRAME:
                raise ValueError("graph task document exceeds the frame limit")
            graph = deserialize_graph(graph_text.encode("utf-8"))
            if graph != self.graph:
                raise PermissionError("worker only accepts the registered S60 graph")
            left = bytes.fromhex(payload["left_hex"])
            right = bytes.fromhex(payload["right_hex"])
            if not left or not right or len(left) > 4096 or len(right) > 4096:
                raise ValueError("S60 operands must contain 1..4096 digits")
            if any(digit >= 60 for digit in left + right):
                raise ValueError("S60 digits must be in 0..59")
            if tuple(left) != encode_integer(decode_integer(left)):
                raise ValueError("left S60 operand is not canonical")
            if tuple(right) != encode_integer(decode_integer(right)):
                raise ValueError("right S60 operand is not canonical")
            trace: dict[str, bytes] = {}
            output = execute_graph(
                graph, self.kernels, self.mappings,
                {"left": left, "right": right}, trace=trace,
            )
            result_bytes = output["result"]
            expected = bytes(encode_integer(decode_integer(left) + decode_integer(right)))
            if result_bytes != expected:
                raise AssertionError("independent integer oracle disagrees with graph result")
            trace_hex = {key: value.hex() for key, value in sorted(trace.items())}
            trace_wire = json.dumps(trace_hex, sort_keys=True, separators=(",", ":")).encode()
            result = {
                "task_id": task_id,
                "worker_id": self.worker_id,
                "status": "success",
                "graph_id": graph.graph_id,
                "result_hex": result_bytes.hex(),
                "sha256": hashlib.sha256(result_bytes).hexdigest(),
                "trace": trace_hex,
                "trace_sha256": hashlib.sha256(trace_wire).hexdigest(),
                "intermediate_count": len(trace_hex),
                "started_at": started,
                "finished_at": time.time(),
            }
            if len(json.dumps(result, separators=(",", ":")).encode()) > MAX_FRAME:
                raise ValueError("graph result and intermediate trace exceed frame limit")
            return result
        except Exception as exc:
            return {
                "task_id": task_id, "worker_id": self.worker_id, "status": "failed",
                "error": (type(exc).__name__ + ": " + str(exc))[:1024],
                "started_at": started, "finished_at": time.time(),
            }


def recv_exact(sock, size):
    chunks = []
    while size:
        part = sock.recv(size)
        if not part:
            raise ConnectionError("typed graph service stream closed")
        chunks.append(part)
        size -= len(part)
    return b"".join(chunks)


def send_json_frame(sock, value):
    raw = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
    if not raw or len(raw) > MAX_FRAME:
        raise ValueError("typed graph RPC frame exceeds 64 KiB")
    sock.sendall(struct.pack("!I", len(raw)) + raw)


def recv_json_frame(sock):
    size = struct.unpack("!I", recv_exact(sock, 4))[0]
    if size < 2 or size > MAX_FRAME:
        raise ValueError("invalid typed graph RPC frame size")
    value = json.loads(recv_exact(sock, size))
    if not isinstance(value, dict):
        raise ValueError("typed graph RPC must be a JSON object")
    return value


class GraphHandler(socketserver.BaseRequestHandler):
    def handle(self):
        self.request.settimeout(30)
        request = recv_json_frame(self.request)
        send_json_frame(self.request, self.server.runtime.execute(request))


class GraphService(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, worker_id):
        self.runtime = GraphRuntime(worker_id)
        super().__init__(("127.0.0.1", 0), GraphHandler)


def service_connector(metadata, address):
    if metadata != {"kind": "service", "service": SERVICE}:
        raise PermissionError("only the typed S60 graph service is exposed")
    return socket.create_connection(address, timeout=10)


def make_task(seed: int, graph_wire: bytes) -> tuple[dict, bytes, bytes]:
    if seed == 1:
        left, right = bytes((59, 59)), bytes((0, 1))
    else:
        left, right = bytes((59, 59, 59, 59)), bytes((1,))
    task = {
        "task_id": f"remote-s60-graph-{seed}",
        "protocol_version": 1,
        "capability": "s60.typed_graph.execute",
        "payload": {
            "graph_json": graph_wire.decode("utf-8"),
            "left_hex": left.hex(),
            "right_hex": right.hex(),
        },
    }
    return task, left, right


def verify_result(task, left, right, result, expected_worker):
    if result.get("status") != "success":
        raise AssertionError("remote graph execution failed: " + str(result.get("error")))
    if result.get("task_id") != task["task_id"] or result.get("worker_id") != expected_worker:
        raise AssertionError("remote graph result identity mismatch")
    expected = bytes(encode_integer(decode_integer(left) + decode_integer(right)))
    if result.get("graph_id") != "s60-add-roundtrip-graph-v1":
        raise AssertionError("remote graph ID mismatch")
    if result.get("result_hex") != expected.hex():
        raise AssertionError("remote S60 graph result mismatch")
    trace = result.get("trace")
    expected_integer = (decode_integer(left) + decode_integer(right)).to_bytes(
        max(1, ((decode_integer(left) + decode_integer(right)).bit_length() + 7) // 8), "big"
    )
    if not isinstance(trace, dict):
        raise AssertionError("remote intermediate trace is missing")
    if bytes.fromhex(trace["add.sum"]) != expected:
        raise AssertionError("remote kernel intermediate mismatch")
    if bytes.fromhex(trace["decode.value"]) != expected_integer:
        raise AssertionError("remote integer mapping intermediate mismatch")
    if bytes.fromhex(trace["reencode.value"]) != expected:
        raise AssertionError("remote inverse/forward mapping reconstruction mismatch")
    trace_wire = json.dumps(trace, sort_keys=True, separators=(",", ":")).encode()
    if hashlib.sha256(trace_wire).hexdigest() != result.get("trace_sha256"):
        raise AssertionError("intermediate trace digest mismatch")
    return {
        "result_bytes": len(expected),
        "result_sha256": hashlib.sha256(expected).hexdigest(),
        "intermediate_count": result["intermediate_count"],
        "trace_sha256": result["trace_sha256"],
    }


def run_peer(url, token, repo, run_id, node_id, target_id, target_address,
             fingerprint, timeout=90):
    service = GraphService(node_id)
    threading.Thread(target=service.serve_forever, daemon=True).start()
    raw = mux = None
    try:
        raw = connect_websocket_retry(url, timeout=min(timeout, 60))
        stream = TLSByteStream(raw, expected_fingerprint=fingerprint)
        stream.settimeout(25)
        challenge = recv_frame(stream)
        nonce = challenge.get("nonce")
        if challenge.get("type") != "challenge" or not isinstance(nonce, str):
            raise PermissionError("invalid controller challenge")
        send_frame(stream, {
            "type": "hello", "node_id": node_id, "repo": repo,
            "run_id": str(run_id), "github_token": token,
            "proof": token_proof(token, nonce, node_id, str(run_id)),
        })
        welcome = recv_frame(stream)
        if welcome.get("type") != "welcome" or welcome.get("worker") != node_id:
            raise PermissionError("controller did not authorize graph worker")
        stream.settimeout(None)
        mux = MuxTunnel(
            stream,
            on_open=lambda metadata: service_connector(metadata, service.server_address),
            stream_id_start=2,
        )
        seed = 1 if node_id == WORKERS[0] else 2
        task, left, right = make_task(seed, serialize_graph(make_graph()))
        peer = mux.open_stream({"kind": "vport", "address": target_address, "port": VPORT}, timeout=20)
        try:
            peer.settimeout(30)
            send_json_frame(peer, task)
            result = recv_json_frame(peer)
            proof = verify_result(task, left, right, result, target_id)
        finally:
            peer.close()
        report_bytes = json.dumps(result, sort_keys=True, separators=(",", ":")).encode()
        report = mux.open_stream({
            "kind": "report", "report_id": node_id + "-s60-graph-1",
            "result": "PASS", "bytes": len(report_bytes),
            "sha256": hashlib.sha256(report_bytes).hexdigest(),
        }, timeout=15)
        report.close()
        print(json.dumps({
            "event": "REMOTE_S60_TYPED_GRAPH_PASS", "worker": node_id,
            "executed_by": target_id, **proof,
        }, sort_keys=True), flush=True)
        if not mux._closed.wait(timeout):
            raise TimeoutError("controller did not close graph worker session")
        return {"worker": node_id, "target": target_id, "task_pass": True, **proof}
    finally:
        if mux is not None:
            mux.close()
        elif raw is not None:
            raw.close()
        service.shutdown()
        service.server_close()


def run_local_integration():
    with tempfile.TemporaryDirectory() as td:
        cert, key = Path(td) / "controller.crt", Path(td) / "controller.key"
        subprocess.run([
            "openssl", "req", "-x509", "-newkey", "rsa:2048", "-sha256",
            "-nodes", "-days", "1", "-keyout", str(key), "-out", str(cert),
            "-subj", "/CN=matrixflow-local-s60-graph",
            "-addext", "subjectAltName=IP:127.0.0.1",
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        os.chmod(key, 0o600)
        fingerprint = certificate_sha256(cert)
        registry = VirtualPortRegistry(WORKERS, port_services={VPORT: SERVICE})
        routes = {WORKERS[0]: WORKERS[1], WORKERS[1]: WORKERS[0]}
        controller = BridgeController(
            list(WORKERS), "local/matrixflow", "local-run", "local", "local-sha",
            certfile=str(cert), keyfile=str(key), source_workers=list(WORKERS),
            routes=routes, expected_reports=2, auth_validator=lambda *args: None,
            port=0, virtual_ports=registry,
        )
        port = controller.start()
        url = f"ws://127.0.0.1:{port}/mfrpc"
        results, errors = {}, []

        def run(node, target):
            try:
                token = "local-graph-test-token-" + node + "-" + "z" * 48
                results[node] = run_peer(
                    url, token, "local/matrixflow", "local-run", node, target,
                    registry.address_for(target), fingerprint, timeout=35,
                )
            except Exception as exc:
                errors.append((node, repr(exc)))

        threads = [
            threading.Thread(target=run, args=(WORKERS[0], WORKERS[1]), daemon=True),
            threading.Thread(target=run, args=(WORKERS[1], WORKERS[0]), daemon=True),
        ]
        try:
            for thread in threads:
                thread.start()
            if not controller.ready.wait(15):
                raise TimeoutError("both graph workers did not authenticate")
            deadline = time.monotonic() + 35
            while time.monotonic() < deadline and not controller.result.is_set():
                if errors:
                    raise AssertionError(errors)
                time.sleep(0.05)
            if errors:
                raise AssertionError(errors)
            if not controller.result.is_set():
                raise TimeoutError(f"received {len(controller.result_record)} of 2 graph task reports")
            time.sleep(1.5)
            controller.close()
            for thread in threads:
                thread.join(8)
            if any(thread.is_alive() for thread in threads):
                raise TimeoutError("graph worker session did not stop")
            if errors:
                raise AssertionError(errors)
            if set(results) != set(WORKERS) or not all(item["task_pass"] for item in results.values()):
                raise AssertionError(results)
            if len(controller.result_record) != 2:
                raise AssertionError(controller.result_record)
            print("LOCAL_AUTHENTICATED_S60_TYPED_GRAPH_PASS", json.dumps({
                "workers": results, "controller_reports": controller.result_record,
            }, sort_keys=True), flush=True)
        finally:
            controller.close()
            for thread in threads:
                thread.join(2)


if __name__ == "__main__":
    run_local_integration()
