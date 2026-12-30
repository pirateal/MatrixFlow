#!/usr/bin/env python3
"""Verify a worker's pinned TLS 1.3 Mux link and controller API route.

This preflight performs no enrollment, heartbeat mutation, job claim or file transfer.
Use an already-enrolled worker credential file; alternatively the bootstrap enrollment
token may be supplied through MATRIXFLOW_WORKER_ENROLLMENT_TOKEN for first contact.
"""
import argparse
import json
import os
import socket
import time
from pathlib import Path

from mux_client import WorkerMuxClient


def verify_mux_connection(controller, port, worker_id, credential, ca_file,
                          server_name=None, timeout=20.0):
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
                b"GET /healthz HTTP/1.1\\r\\n"
                b"Host: matrixflow-controller\\r\\n"
                b"Connection: close\\r\\n\\r\\n"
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
        first_line = response.split(b"\\r\\n", 1)[0].decode("ascii", errors="replace")
        if not first_line.startswith("HTTP/1.") or " 200 " not in first_line:
            raise ConnectionError("controller API route returned: " + first_line)
        if b"matrixflow-service-desktop-controller" not in response:
            raise ConnectionError("controller health response did not contain the expected service identity")
        return {
            "worker_id": worker_id,
            "controller": controller,
            "port": int(port),
            "tls_version": tls_version,
            "api_status": first_line,
            "mux_authenticated": True,
            "controller_api_routed": True,
        }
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
    args = parser.parse_args()

    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if not 2 <= args.timeout <= 60:
        parser.error("--timeout must be between 2 and 60 seconds")

    credential_path = Path(args.credential_file).expanduser()
    credential = credential_path.read_text().strip() if credential_path.is_file() else os.getenv("MATRIXFLOW_WORKER_ENROLLMENT_TOKEN", "")
    result = verify_mux_connection(
        args.controller, args.port, args.worker_id, credential, args.ca,
        args.server_name, args.timeout,
    )
    print("MATRIXFLOW_MUX_PREFLIGHT_PASS " + json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
