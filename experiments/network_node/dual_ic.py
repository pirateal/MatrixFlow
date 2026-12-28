#!/usr/bin/env python3
"""MatrixFlow Dual-IC v1: framed FP4 tile protocol and CPU-cache-aware worker.

This is a software prototype of two logical circuits, not a quantum processor
or physical integrated circuit. Values are unsigned nibbles (0..15); each value
is carried in one byte on the wire for clarity. Packing can be added later.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import socket
import socketserver
import struct
import threading
import time

MAX_HEADER = 64 * 1024
MAX_PAYLOAD = 8 * 1024 * 1024
PROTOCOL = "MF-ICP/1"


def cache_inventory():
    """Read Linux sysfs cache topology; report measured values, never estimates."""
    root = "/sys/devices/system/cpu/cpu0/cache"
    caches = []
    try:
        for name in sorted(os.listdir(root)):
            base = os.path.join(root, name)
            try:
                with open(os.path.join(base, "level"), encoding="ascii") as f:
                    level = int(f.read().strip())
                with open(os.path.join(base, "type"), encoding="ascii") as f:
                    kind = f.read().strip()
                with open(os.path.join(base, "size"), encoding="ascii") as f:
                    size = f.read().strip()
                with open(os.path.join(base, "shared_cpu_list"), encoding="ascii") as f:
                    shared = f.read().strip()
                caches.append({"level": level, "type": kind, "size": size,
                               "shared_cpu_list": shared})
            except (OSError, ValueError):
                continue
    except OSError:
        pass
    return caches


def _recv_exact(sock, n):
    parts = []
    while n:
        chunk = sock.recv(n)
        if not chunk:
            raise ConnectionError("peer closed during frame")
        parts.append(chunk)
        n -= len(chunk)
    return b"".join(parts)


def send_frame(sock, header, payload=b""):
    raw = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    if len(raw) > MAX_HEADER or len(payload) > MAX_PAYLOAD:
        raise ValueError("frame exceeds protocol limits")
    sock.sendall(struct.pack("!II", len(raw), len(payload)) + raw + payload)


def recv_frame(sock):
    hlen, plen = struct.unpack("!II", _recv_exact(sock, 8))
    if not 1 <= hlen <= MAX_HEADER or plen > MAX_PAYLOAD:
        raise ValueError("invalid frame lengths")
    header = json.loads(_recv_exact(sock, hlen))
    payload = _recv_exact(sock, plen) if plen else b""
    if not isinstance(header, dict) or header.get("protocol") != PROTOCOL:
        raise ValueError("protocol mismatch")
    return header, payload


def validate_fp4(payload):
    if any(value > 15 for value in payload):
        raise ValueError("FP4 tile contains a value outside 0..15")
    return payload


def transform(values, operation):
    validate_fp4(values)
    if operation == "identity":
        return bytes(values)
    if operation == "xor5":
        return bytes(v ^ 5 for v in values)
    if operation == "add3":
        return bytes((v + 3) & 15 for v in values)
    if operation == "nonlinear":
        return bytes((v * v + 3 * v + 1) & 15 for v in values)
    raise ValueError("unsupported operation: " + str(operation))


class CircuitB:
    """Remote tile store and deterministic transform/reconstruction circuit."""
    def __init__(self):
        self.tiles = {}
        self.lock = threading.Lock()

    def handle(self, header, payload):
        op = header.get("op")
        if op == "HELLO":
            return {"op": "HELLO_ACK", "node": "circuit-b", "protocol": PROTOCOL}, b""
        if op == "CAPS":
            return {"op": "CAPS_ACK", "node": "circuit-b",
                    "cache": cache_inventory(), "fp4_values": 16,
                    "operations": ["identity", "xor5", "add3", "nonlinear"]}, b""
        if op == "TILE":
            tile_id = str(header.get("tile_id", ""))
            if not tile_id or len(tile_id) > 128:
                raise ValueError("invalid tile_id")
            validate_fp4(payload)
            with self.lock:
                self.tiles[tile_id] = bytes(payload)
            return {"op": "TILE_ACK", "tile_id": tile_id,
                    "bytes": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest()}, b""
        if op == "EXEC":
            tile_id = str(header.get("tile_id", ""))
            with self.lock:
                tile = self.tiles.get(tile_id)
            if tile is None:
                raise KeyError("unknown tile: " + tile_id)
            result = transform(tile, header.get("operation", "identity"))
            return {"op": "RESULT", "tile_id": tile_id,
                    "operation": header.get("operation"),
                    "bytes": len(result),
                    "sha256": hashlib.sha256(result).hexdigest()}, result
        if op == "FEEDBACK":
            validate_fp4(payload)
            result = transform(payload, header.get("operation", "identity"))
            return {"op": "FEEDBACK_ACK", "bytes": len(result),
                    "sha256": hashlib.sha256(result).hexdigest()}, result
        raise ValueError("unknown operation: " + str(op))


class Handler(socketserver.BaseRequestHandler):
    def handle(self):
        circuit = self.server.circuit
        self.request.settimeout(30)
        while True:
            try:
                header, payload = recv_frame(self.request)
            except (ConnectionError, OSError):
                return
            except Exception as exc:
                try:
                    send_frame(self.request, {"protocol": PROTOCOL, "op": "ERROR",
                                              "error": str(exc)})
                except OSError:
                    pass
                return
            try:
                response, body = circuit.handle(header, payload)
                response["protocol"] = PROTOCOL
            except Exception as exc:
                response, body = {"protocol": PROTOCOL, "op": "ERROR",
                                  "error": str(exc)}, b""
            send_frame(self.request, response, body)


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True
    def __init__(self, address):
        self.circuit = CircuitB()
        super().__init__(address, Handler)


class Client:
    def __init__(self, host, port, timeout=10):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.sock.settimeout(timeout)

    def call(self, op, payload=b"", **fields):
        send_frame(self.sock, {"protocol": PROTOCOL, "op": op, **fields}, payload)
        header, body = recv_frame(self.sock)
        if header.get("op") == "ERROR":
            raise RuntimeError(header.get("error", "remote error"))
        return header, body

    def close(self):
        self.sock.close()


def serve(args):
    server = Server((args.host, args.port))
    print(json.dumps({"event": "listening", "host": args.host,
                      "port": server.server_address[1],
                      "cache": cache_inventory()}), flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        server.server_close()


def bench(args):
    values = bytes((i * 7 + 3) & 15 for i in range(args.elements))
    client = Client(args.host, args.port)
    try:
        hello, _ = client.call("HELLO")
        caps, _ = client.call("CAPS")
        tile_id = "bench-" + str(time.time_ns())
        tile, _ = client.call("TILE", values, tile_id=tile_id)
        start = time.perf_counter()
        count = 0
        result = b""
        for _ in range(args.iterations):
            meta, result = client.call("EXEC", tile_id=tile_id,
                                       operation=args.operation)
            count += len(result)
        elapsed = time.perf_counter() - start
        print(json.dumps({
            "protocol": PROTOCOL, "hello": hello, "remote_caps": caps,
            "tile_ack": tile, "operation": args.operation,
            "iterations": args.iterations, "elements_per_iteration": len(values),
            "result_sha256": hashlib.sha256(result).hexdigest(),
            "round_trips_per_second": args.iterations / elapsed,
            "elements_per_second": count / elapsed,
            "elapsed_seconds": elapsed,
            "local_cache": cache_inventory()
        }, sort_keys=True), flush=True)
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("serve")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=19091)
    p.set_defaults(func=serve)
    p = sub.add_parser("bench")
    p.add_argument("--host", required=True)
    p.add_argument("--port", type=int, default=19091)
    p.add_argument("--elements", type=int, default=4096)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--operation", choices=["identity", "xor5", "add3", "nonlinear"],
                   default="nonlinear")
    p.set_defaults(func=bench)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
