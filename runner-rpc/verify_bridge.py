#!/usr/bin/env python3
"""Verify reverse-tunnel connectivity and byte-for-byte integrity."""
import argparse
import hashlib
import os
import socket
import time


def verify(port: int, size_mib: int, timeout: float) -> dict:
    seed = f"MatrixFlow-RPC-bridge:{port}:{time.time_ns()}".encode()
    block = hashlib.sha256(seed).digest()
    payload = (block * ((size_mib * 1024 * 1024 // len(block)) + 1))[: size_mib * 1024 * 1024]
    started = time.perf_counter()
    with socket.create_connection(("127.0.0.1", port), timeout=timeout) as sock:
        sock.settimeout(timeout)
        sock.sendall(payload)
        received = bytearray()
        while len(received) < len(payload):
            part = sock.recv(min(65536, len(payload) - len(received)))
            if not part:
                raise RuntimeError(f"port {port}: peer closed after {len(received)} bytes")
            received.extend(part)
    elapsed = time.perf_counter() - started
    expected = hashlib.sha256(payload).hexdigest()
    actual = hashlib.sha256(received).hexdigest()
    if actual != expected or len(received) != len(payload):
        raise RuntimeError(f"port {port}: payload integrity failure")
    return {
        "port": port,
        "bytes": len(payload),
        "sha256": actual,
        "elapsed_seconds": round(elapsed, 3),
        "throughput_mib_s": round(len(payload) / (1024 * 1024) / max(elapsed, 1e-9), 2),
        "integrity": "PASS",
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ports", nargs="+", type=int, required=True)
    parser.add_argument("--size-mib", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=45)
    args = parser.parse_args()
    results = [verify(port, args.size_mib, args.timeout) for port in args.ports]
    for result in results:
        print(result, flush=True)
    print(f"BRIDGE_PATHS_VERIFIED={len(results)}", flush=True)
    print(f"TOTAL_BYTES_VERIFIED={sum(x['bytes'] for x in results)}", flush=True)


if __name__ == "__main__":
    main()
