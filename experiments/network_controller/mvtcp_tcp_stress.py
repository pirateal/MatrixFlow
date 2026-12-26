#!/usr/bin/env python3
"""Four concurrent TCP sessions for the MVTCP cross-runner stress test."""
from __future__ import annotations

import argparse
import hashlib
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

PORT_B = 23102
CONNECTIONS = 8
PAYLOAD = bytes(range(256)) * 1024
TIMEOUT = 240


def receive_all(sock: socket.socket) -> bytes:
    chunks = []
    while True:
        chunk = sock.recv(4096)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)


def server(local_ip: str) -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((local_ip, PORT_B))
    listener.listen(CONNECTIONS)
    listener.settimeout(TIMEOUT)
    print("MVTCP_TCP_STRESS_SERVER_READY", flush=True)
    accepted = []
    started = time.perf_counter()
    try:
        for _ in range(CONNECTIONS):
            conn, address = listener.accept()
            conn.settimeout(TIMEOUT)
            accepted.append(conn)
            print("MVTCP_TCP_STRESS_SERVER_ACCEPT peer=" + str(address), flush=True)

        def serve(index: int, conn: socket.socket) -> tuple[int, int, str]:
            with conn:
                received = receive_all(conn)
                digest = hashlib.sha256(received).hexdigest()
                assert received == PAYLOAD, (index, len(received), digest)
                conn.sendall(received)
                conn.shutdown(socket.SHUT_WR)
                return index, len(received), digest

        results = []
        with ThreadPoolExecutor(max_workers=CONNECTIONS) as pool:
            futures = [pool.submit(serve, index, conn) for index, conn in enumerate(accepted)]
            for future in as_completed(futures):
                results.append(future.result())
        for index, size, digest in sorted(results):
            print(f"MVTCP_TCP_STRESS_SERVER_FLOW index={index} bytes={size} sha256={digest}", flush=True)
        total = sum(size for _, size, _ in results)
        assert total == CONNECTIONS * len(PAYLOAD), total
        elapsed = max(time.perf_counter() - started, 1e-9)
        rate = (total / (1024 * 1024)) / elapsed
        print(
            f"MVTCP_TCP_STRESS_SERVER_PASS connections={len(results)} bytes={total} "
            f"elapsed_seconds={elapsed:.3f} mib_per_second={rate:.3f}", flush=True
        )
    finally:
        listener.close()
        for conn in accepted:
            try:
                conn.close()
            except OSError:
                pass


def client(local_ip: str, peer_ip: str) -> None:
    barrier = threading.Barrier(CONNECTIONS)

    def run_flow(index: int) -> tuple[int, int, str]:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(TIMEOUT)
        try:
            sock.bind((local_ip, 0))
            sock.connect((peer_ip, PORT_B))
            barrier.wait(timeout=TIMEOUT)
            for offset in range(0, len(PAYLOAD), 1024):
                sock.sendall(PAYLOAD[offset:offset + 1024])
            sock.shutdown(socket.SHUT_WR)
            reply = receive_all(sock)
            digest = hashlib.sha256(reply).hexdigest()
            assert reply == PAYLOAD, (index, len(reply), digest)
            return index, len(reply), digest
        finally:
            sock.close()

    results = []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=CONNECTIONS) as pool:
        futures = [pool.submit(run_flow, index) for index in range(CONNECTIONS)]
        for future in as_completed(futures):
            results.append(future.result())
    for index, size, digest in sorted(results):
        print(f"MVTCP_TCP_STRESS_CLIENT_FLOW index={index} bytes={size} sha256={digest}", flush=True)
    total = sum(size for _, size, _ in results)
    assert total == CONNECTIONS * len(PAYLOAD), total
    elapsed = max(time.perf_counter() - started, 1e-9)
    rate = (total / (1024 * 1024)) / elapsed
    print(
        f"MVTCP_TCP_STRESS_CLIENT_PASS connections={len(results)} bytes={total} "
        f"elapsed_seconds={elapsed:.3f} mib_per_second={rate:.3f}", flush=True
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--role", choices=("server", "client"), required=True)
    parser.add_argument("--local-ip", required=True)
    parser.add_argument("--peer-ip", required=True)
    args = parser.parse_args()
    if args.role == "server":
        server(args.local_ip)
    else:
        client(args.local_ip, args.peer_ip)


if __name__ == "__main__":
    main()
