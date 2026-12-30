#!/usr/bin/env python3
"""Verify a worker's pinned TLS 1.3 Mux link and controller API route.

This preflight performs no enrollment, heartbeat mutation, job claim or file transfer.
Use an already-enrolled worker credential file; alternatively the bootstrap enrollment
token may be supplied through MATRIXFLOW_WORKER_ENROLLMENT_TOKEN for first contact.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from mux_client import WorkerMuxClient


def verify_mux_connection(controller, port, worker_id, credential, ca_file,
                          server_name=None, timeout=20.0, peer_target_worker_id=None,
                          peer_bytes=262144, peer_seed=1, test_peer_ollama=False):
    if not isinstance(credential, str) or len(credential) < 24:
        raise ValueError("a worker credential or enrollment token is required")
    if not Path(ca_file).is_file():
        raise FileNotFoundError("Mux CA certificate file not found")

    client = WorkerMuxClient(
        controller, port, worker_id, credential, ca_file,
        server_name or controller,
    ).start()
    try:
        deadline = time.monotonic() + timeout
        mux = None
        while time.monotonic() < deadline:
            candidate = client.mux
            if candidate is not None and not candidate._closed.is_set():
                mux = candidate
                break
            time.sleep(0.1)
        if mux is None:
            raise TimeoutError("worker could not establish an authenticated Mux session")

        tls_version = mux.transport.version()
        if tls_version != "TLSv1.3":
            raise RuntimeError("Mux session negotiated " + str(tls_version) + ", expected TLSv1.3")

        with client.open_api_stream(timeout=max(1.0, deadline - time.monotonic())) as stream:
            stream.settimeout(timeout)
            stream.sendall(
                b"GET /healthz HTTP/1.1\r\n"
                b"Host: matrixflow-controller\r\n"
                b"Connection: close\r\n\r\n"
            )
            chunks = []
            total = 0
            while True:
                part = stream.recv(4096)
                if not part:
                    break
                total += len(part)
                if total > 65536:
                    raise ValueError("controller health response exceeded 64 KiB")
                chunks.append(part)

        response = b"".join(chunks)
        first_line = response.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
        if not first_line.startswith("HTTP/1.") or " 200 " not in first_line:
            raise ConnectionError("controller API route returned: " + first_line)
        if b"matrixflow-service-desktop-controller" not in response:
            raise ConnectionError("controller health response did not contain the expected service identity")
        result = {
            "worker_id": worker_id,
            "controller": controller,
            "port": int(port),
            "tls_version": tls_version,
            "api_status": first_line,
            "mux_authenticated": True,
            "controller_api_routed": True,
        }
        if test_peer_ollama and not peer_target_worker_id:
            raise ValueError("--test-peer-ollama requires --peer-target-worker-id")
        if peer_target_worker_id:
            if (not isinstance(peer_target_worker_id, str) or not peer_target_worker_id
                    or len(peer_target_worker_id) > 96 or peer_target_worker_id == worker_id):
                raise ValueError("peer target must be another valid worker ID")
            if type(peer_bytes) is not int or not 1 <= peer_bytes <= 1_048_576:
                raise ValueError("peer_bytes must be between 1 and 1048576")
            if type(peer_seed) is not int or not 0 <= peer_seed <= 0xFFFFFFFF:
                raise ValueError("peer_seed must be an unsigned 32-bit integer")

            payload = hashlib.shake_256(
                ("matrixflow-worker-peer-preflight-v1:" + str(peer_seed)).encode("ascii")
            ).digest(peer_bytes)
            expected_sha256 = hashlib.sha256(payload).hexdigest()
            peer_started = time.monotonic()
            received = bytearray()
            with client.open_peer_stream(peer_target_worker_id, "matrixflow_echo", timeout=timeout) as peer:
                peer.settimeout(timeout)
                peer.sendall(payload)
                while len(received) < peer_bytes:
                    part = peer.recv(min(65536, peer_bytes - len(received)))
                    if not part:
                        raise ConnectionError("peer closed before the diagnostic echo finished")
                    received.extend(part)
            peer_elapsed = max(0.0, time.monotonic() - peer_started)
            peer_sha256 = hashlib.sha256(received).hexdigest()
            if len(received) != peer_bytes or peer_sha256 != expected_sha256:
                raise ConnectionError("peer echo length or SHA-256 verification failed")
            result["peer_route"] = {
                "target_worker_id": peer_target_worker_id,
                "service": "matrixflow_echo",
                "bytes_verified": len(received),
                "sha256": peer_sha256,
                "elapsed_seconds": round(peer_elapsed, 6),
                "mib_per_second": round(
                    (len(received) / (1024 * 1024)) / peer_elapsed, 3
                ) if peer_elapsed else 0.0,
            }

            if test_peer_ollama:
                request = (
                    b"GET /api/tags HTTP/1.1\r\n"
                    b"Host: matrixflow-peer-ollama\r\n"
                    b"Connection: close\r\n\r\n"
                )
                response_parts = []
                response_size = 0
                with client.open_peer_stream(peer_target_worker_id, "ollama_api", timeout=timeout) as peer:
                    peer.settimeout(timeout)
                    peer.sendall(request)
                    while True:
                        part = peer.recv(4096)
                        if not part:
                            break
                        response_size += len(part)
                        if response_size > 65536:
                            raise ValueError("peer Ollama response exceeded 64 KiB")
                        response_parts.append(part)
                ollama_response = b"".join(response_parts)
                ollama_status = ollama_response.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
                if not ollama_status.startswith("HTTP/1.") or " 200 " not in ollama_status:
                    raise ConnectionError("peer Ollama service returned: " + ollama_status)
                result["peer_ollama"] = {
                    "target_worker_id": peer_target_worker_id,
                    "http_status": ollama_status,
                    "response_bytes": response_size,
                }
        return result
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controller", required=True, help="Controller DNS name or private IP")
    parser.add_argument("--port", type=int, default=9445)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--credential-file", default=str(Path.home() / ".config/matrixflow/worker.token"))
    parser.add_argument("--ca", required=True, help="Pinned controller CA/server certificate")
    parser.add_argument("--server-name", default=None, help="Certificate DNS SAN; defaults to --controller")
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--peer-target-worker-id", default=None,
                        help="Optionally verify a peer worker's matrixflow_echo route")
    parser.add_argument("--peer-bytes", type=int, default=262144)
    parser.add_argument("--peer-seed", type=int, default=1)
    parser.add_argument("--test-peer-ollama", action="store_true",
                        help="Also GET /api/tags from the peer's worker-local Ollama service")
    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if not 2 <= args.timeout <= 60:
        parser.error("--timeout must be between 2 and 60 seconds")

    credential_path = Path(args.credential_file).expanduser()
    credential = credential_path.read_text().strip() if credential_path.is_file() else os.getenv("MATRIXFLOW_WORKER_ENROLLMENT_TOKEN", "")
    result = verify_mux_connection(
        args.controller, args.port, args.worker_id, credential, args.ca,
        args.server_name, args.timeout, args.peer_target_worker_id,
        args.peer_bytes, args.peer_seed, args.test_peer_ollama,
    )
    print("MATRIXFLOW_MUX_PREFLIGHT_PASS " + json.dumps(result, sort_keys=True))
    if args.peer_target_worker_id:
        print("MATRIXFLOW_PEER_PREFLIGHT_PASS " + json.dumps(result.get("peer_route"), sort_keys=True))
        if args.test_peer_ollama:
            print("MATRIXFLOW_PEER_OLLAMA_PREFLIGHT_PASS " + json.dumps(result.get("peer_ollama"), sort_keys=True))


if __name__ == "__main__":
    main()
