#!/usr/bin/env python3
"""Four simultaneous TCP flows for the MVTCP cross-runner stress test."""
from __future__ import annotations
import argparse
import hashlib
import socket
import threading

PORT_B = 23102
CONNECTIONS = 4
PAYLOAD = bytes(range(256)) * 64

def server(local_ip: str) -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind((local_ip, PORT_B))
    listener.listen(CONNECTIONS)
    listener.settimeout(90)
    print("MVTCP_TCP_STRESS_SERVER_READY", flush=True)
    results = []
    errors = []
    lock = threading.Lock()
    def handle(index: int, conn: socket.socket) -> None:
        try:
            with conn:
                conn.settimeout(90)
                chunks = []
                while True:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    chunks.append(chunk)
                received = b"".join(chunks)
                digest = hashlib.sha256(received).hexdigest()
                assert received == PAYLOAD, (index, len(received), digest)
                conn.sendall(received)
                conn.shutdown(socket.SHUT_WR)
                with lock:
                    results.append((index, len(received), digest))
                print(f"MVTCP_TCP_STRESS_SERVER_FLOW index={index} bytes={len(received)} sha256={digest}", flush=True)
        except Exception as exc:
            with lock:
                errors.append(f"flow {index}: {exc}")
    threads = []
    try:
        for index in range(CONNECTIONS):
            conn, _ = listener.accept()
            thread = threading.Thread(target=handle, args=(index, conn))
            thread.start()
            threads.append(thread)
    finally:
        listener.close()
    for thread in threads:
        thread.join(100)
    assert all(not thread.is_alive() for thread in threads), "server flow thread timeout"
    assert not errors, errors
    assert len(results) == CONNECTIONS, results
    print(f"MVTCP_TCP_STRESS_SERVER_PASS connections={len(results)} bytes={sum(x[1] for x in results)}", flush=True)

def client(local_ip: str, peer_ip: str) -> None:
    results = []
    errors = []
    lock = threading.Lock()
    def run(index: int) -> None:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(90)
            sock.bind((local_ip, 0))
            sock.connect((peer_ip, PORT_B))
            for offset in range(0, len(PAYLOAD), 1024):
                sock.sendall(PAYLOAD[offset:offset + 1024])
            sock.shutdown(socket.SHUT_WR)
            chunks = []
            while True:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                chunks.append(chunk)
            reply = b"".join(chunks)
            digest = hashlib.sha256(reply).hexdigest()
            assert reply == PAYLOAD, (index, len(reply), digest)
            with lock:
                results.append((index, len(reply), digest))
            sock.close()
        except Exception as exc:
            with lock:
                errors.append(f"flow {index}: {exc}")
    threads = [threading.Thread(target=run, args=(i,)) for i in range(CONNECTIONS)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(100)
    assert all(not thread.is_alive() for thread in threads), "client flow thread timeout"
    assert not errors, errors
    assert len(results) == CONNECTIONS, results
    results.sort()
    for index, size, digest in results:
        print(f"MVTCP_TCP_STRESS_CLIENT_FLOW index={index} bytes={size} sha256={digest}", flush=True)
    print(f"MVTCP_TCP_STRESS_CLIENT_PASS connections={len(results)} bytes={sum(x[1] for x in results)}", flush=True)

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
