#!/usr/bin/env python3
"""Eight-node TCP/IP full-mesh acceptance test over a private Tailscale network."""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

NODES = 8
PORT = 43123
PAYLOAD_SIZE = 65536
MAX_HEADER = 4096


def read_exact(sock: socket.socket, size: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < size:
        part = sock.recv(size - len(chunks))
        if not part:
            raise ConnectionError(f"socket closed after {len(chunks)}/{size} bytes")
        chunks.extend(part)
    return bytes(chunks)


def payload_for(src: int, dst: int) -> bytes:
    return bytes((src * 31 + dst * 17 + i * 13) & 0xFF for i in range(PAYLOAD_SIZE))


def send_frame(sock: socket.socket, header: dict, payload: bytes) -> None:
    raw = json.dumps(header, separators=(",", ":"), sort_keys=True).encode()
    sock.sendall(struct.pack("!I", len(raw)) + raw + payload)


def recv_frame(sock: socket.socket) -> tuple[dict, bytes]:
    size = struct.unpack("!I", read_exact(sock, 4))[0]
    if not 1 <= size <= MAX_HEADER:
        raise ValueError(f"invalid header length {size}")
    header = json.loads(read_exact(sock, size))
    length = int(header["payload_length"])
    if not 0 <= length <= 1024 * 1024:
        raise ValueError(f"invalid payload length {length}")
    return header, read_exact(sock, length)


class Receiver:
    def __init__(self, node: int, bind_ip: str):
        self.node = node
        self.bind_ip = bind_ip
        self.received: set[int] = set()
        self.errors: list[str] = []
        self.lock = threading.Lock()
        self.complete = threading.Event()
        self.stop = threading.Event()
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server.bind((bind_ip, PORT))
        self.server.listen(16)
        self.server.settimeout(1)
        self.thread = threading.Thread(target=self.accept_loop, daemon=True)

    def start(self):
        self.thread.start()

    def accept_loop(self):
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = []
            while not self.stop.is_set() and len(self.received) + len(self.errors) < NODES - 1:
                try:
                    conn, _ = self.server.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                futures.append(pool.submit(self.handle, conn))
            for future in futures:
                try:
                    future.result(timeout=45)
                except Exception as exc:
                    with self.lock:
                        self.errors.append(str(exc))
            self.complete.set()

    def handle(self, conn: socket.socket):
        with conn:
            conn.settimeout(30)
            header, payload = recv_frame(conn)
            src = int(header["src"])
            expected = payload_for(src, self.node)
            digest = hashlib.sha256(payload).hexdigest()
            if (int(header["dst"]) != self.node or src == self.node
                    or not 0 <= src < NODES or header.get("run") != RUN_ID
                    or len(payload) != PAYLOAD_SIZE
                    or payload != expected
                    or header.get("sha256") != digest):
                raise ValueError(f"invalid payload from node {src}")
            with self.lock:
                if src in self.received:
                    raise ValueError(f"duplicate connection from node {src}")
                self.received.add(src)
                if len(self.received) == NODES - 1:
                    self.complete.set()
            ack = {"ok": True, "src": self.node, "dst": src, "sha256": digest}
            raw = json.dumps(ack, separators=(",", ":"), sort_keys=True).encode()
            conn.sendall(struct.pack("!I", len(raw)) + raw)

    def close(self):
        self.stop.set()
        self.server.close()
        self.thread.join(timeout=3)


RUN_ID = ""


def connect_and_send(src: int, dst: int, ip: str, run_id: str):
    payload = payload_for(src, dst)
    digest = hashlib.sha256(payload).hexdigest()
    deadline = time.monotonic() + 120
    last_error = None
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((ip, PORT), timeout=8) as sock:
                sock.settimeout(30)
                header = {
                    "run": run_id, "src": src, "dst": dst,
                    "payload_length": len(payload), "sha256": digest,
                }
                send_frame(sock, header, payload)
                ack_len = struct.unpack("!I", read_exact(sock, 4))[0]
                if not 1 <= ack_len <= MAX_HEADER:
                    raise ValueError(f"bad ACK length from node {dst}")
                ack = json.loads(read_exact(sock, ack_len))
                if ack != {"ok": True, "src": dst, "dst": src, "sha256": digest}:
                    raise ValueError(f"bad ACK from node {dst}: {ack}")
                return dst, len(payload), digest
        except (OSError, TimeoutError, ConnectionError) as exc:
            last_error = exc
            time.sleep(1)
    raise TimeoutError(f"node {src} could not complete TCP exchange with node {dst} at {ip}: {last_error}")


def main():
    global RUN_ID
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=int, required=True, choices=range(NODES))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--ip-dir", required=True)
    args = parser.parse_args()
    RUN_ID = args.run_id

    ips = {}
    for node in range(NODES):
        path = Path(args.ip_dir) / f"worker-{node}.ip"
        ips[node] = path.read_text().strip()
        socket.inet_aton(ips[node])

    own_ip = ips[args.worker]
    receiver = Receiver(args.worker, own_ip)
    receiver.start()
    started = time.perf_counter()
    try:
        results = []
        with ThreadPoolExecutor(max_workers=NODES - 1) as pool:
            futures = [
                pool.submit(connect_and_send, args.worker, dst, ips[dst], args.run_id)
                for dst in range(NODES) if dst != args.worker
            ]
            for future in as_completed(futures):
                results.append(future.result())
        if not receiver.complete.wait(150):
            raise TimeoutError(
                f"node {args.worker} received {len(receiver.received)}/7 inbound TCP connections"
            )
        if receiver.errors:
            raise RuntimeError("; ".join(receiver.errors))
        expected_sources = set(range(NODES)) - {args.worker}
        if receiver.received != expected_sources:
            raise RuntimeError(f"inbound peer mismatch: {sorted(receiver.received)}")
        elapsed = (time.perf_counter() - started) * 1000
        print(f"TCP_WORKER={args.worker}")
        print(f"TAILSCALE_IPV4={own_ip}")
        print(f"TCP_OUTBOUND_PEERS={len(results)}")
        print(f"TCP_INBOUND_PEERS={len(receiver.received)}")
        print(f"TCP_BYTES_SENT={len(results) * PAYLOAD_SIZE}")
        print(f"TCP_BYTES_RECEIVED={len(receiver.received) * PAYLOAD_SIZE}")
        print(f"TCP_ELAPSED_MS={elapsed:.2f}")
        print("TCP_FULL_MESH_NODE=PASS")
    finally:
        receiver.close()


if __name__ == "__main__":
    main()
