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
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from mux_client import WorkerMuxClient


def collect_host_profile():
    """Read local platform, CPU/cache and memory information without network probes."""
    raw_arch = platform.machine().lower()
    architecture = {
        "amd64": "x86_64",
        "x86_64": "x86_64",
        "arm64": "aarch64",
        "aarch64": "aarch64",
    }.get(raw_arch, raw_arch)

    os_release = {}
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if "=" in line and not line.startswith("#"):
                key, value = line.split("=", 1)
                os_release[key] = value.strip().strip('"').strip("'")
    except OSError:
        pass

    cpu_model = ""
    try:
        for line in Path("/proc/cpuinfo").read_text(errors="replace").splitlines():
            if line.lower().startswith(("model name", "hardware", "processor")) and ":" in line:
                candidate = line.split(":", 1)[1].strip()
                if candidate and not candidate.isdigit():
                    cpu_model = candidate[:160]
                    break
    except OSError:
        pass

    caches = []
    cache_root = Path("/sys/devices/system/cpu/cpu0/cache")
    for entry in sorted(cache_root.glob("index*")) if cache_root.exists() else []:
        try:
            caches.append({
                "level": (entry / "level").read_text().strip(),
                "type": (entry / "type").read_text().strip(),
                "size": (entry / "size").read_text().strip(),
                "shared_cpu_list": (entry / "shared_cpu_list").read_text().strip(),
            })
        except OSError:
            continue

    memory_total_mb = 0
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                memory_total_mb = int(line.split()[1]) // 1024
                break
    except (OSError, ValueError, IndexError):
        pass

    python_supported = sys.version_info >= (3, 10)
    supported_architecture = architecture in ("x86_64", "aarch64")
    supported_os = platform.system() == "Linux" and os_release.get("ID", "").lower() == "ubuntu"
    fp4_path = Path(__file__).with_name("libmatrixflow_fp4.so")
    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "os": {
            "id": os_release.get("ID", ""),
            "version_id": os_release.get("VERSION_ID", ""),
            "pretty_name": os_release.get("PRETTY_NAME", platform.platform())[:200],
            "kernel": platform.release()[:160],
        },
        "architecture": architecture,
        "cpu_model": cpu_model,
        "logical_cpu_count": os.cpu_count() or 1,
        "memory_total_mb": memory_total_mb,
        "cpu_caches": caches,
        "python_version": platform.python_version(),
        "python_supported": python_supported,
        "c_compiler_available": bool(shutil.which("cc") or shutil.which("clang")),
        "native_fp4_library_present": fp4_path.is_file(),
        "supported_architecture": supported_architecture,
        "supported_os": supported_os,
        "host_supported": supported_architecture and supported_os and python_supported,
    }


def write_qualification_report(path, result):
    """Write a credential-free JSON report with owner-only permissions."""
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(str(destination), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as report:
        json.dump(result, report, indent=2, sort_keys=True)
        report.write("\n")
    os.chmod(destination, 0o600)
    return str(destination)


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
            "host": collect_host_profile(),
            "worker_id": worker_id,
            "controller": controller,
            "port": int(port),
            "tls_version": tls_version,
            "api_status": first_line,
            "mux_authenticated": True,
            "controller_api_routed": True,
        }
        peer_targets = (
            [peer_target_worker_id]
            if isinstance(peer_target_worker_id, str)
            else list(peer_target_worker_id or [])
        )
        if test_peer_ollama and not peer_targets:
            raise ValueError("--test-peer-ollama requires at least one --peer-target-worker-id")
        if len(peer_targets) != len(set(peer_targets)):
            raise ValueError("peer target worker IDs must be unique")
        for target_worker_id in peer_targets:
            if (not isinstance(target_worker_id, str) or not target_worker_id
                    or len(target_worker_id) > 96 or target_worker_id == worker_id):
                raise ValueError("each peer target must be another valid worker ID")
        if peer_targets:
            if type(peer_bytes) is not int or not 1 <= peer_bytes <= 1_048_576:
                raise ValueError("peer_bytes must be between 1 and 1048576")
            if type(peer_seed) is not int or not 0 <= peer_seed <= 0xFFFFFFFF:
                raise ValueError("peer_seed must be an unsigned 32-bit integer")

            payload = hashlib.shake_256(
                ("matrixflow-worker-peer-preflight-v1:" + str(peer_seed)).encode("ascii")
            ).digest(peer_bytes)
            expected_sha256 = hashlib.sha256(payload).hexdigest()
            peer_routes = []
            peer_ollama_results = []
            for target_worker_id in peer_targets:
                peer_started = time.monotonic()
                received = bytearray()
                with client.open_peer_stream(target_worker_id, "matrixflow_echo", timeout=timeout) as peer:
                    peer.settimeout(timeout)
                    peer.sendall(payload)
                    while len(received) < peer_bytes:
                        part = peer.recv(min(65536, peer_bytes - len(received)))
                        if not part:
                            raise ConnectionError(
                                "peer " + target_worker_id + " closed before the diagnostic echo finished"
                            )
                        received.extend(part)
                peer_elapsed = max(0.0, time.monotonic() - peer_started)
                peer_sha256 = hashlib.sha256(received).hexdigest()
                if len(received) != peer_bytes or peer_sha256 != expected_sha256:
                    raise ConnectionError(
                        "peer " + target_worker_id + " echo length or SHA-256 verification failed"
                    )
                peer_routes.append({
                    "target_worker_id": target_worker_id,
                    "service": "matrixflow_echo",
                    "bytes_verified": len(received),
                    "peer_seed": peer_seed,
                    "sha256": peer_sha256,
                    "elapsed_seconds": round(peer_elapsed, 6),
                    "mib_per_second": round(
                        (len(received) / (1024 * 1024)) / peer_elapsed, 3
                    ) if peer_elapsed else 0.0,
                })

                if test_peer_ollama:
                    request = (
                        b"GET /api/tags HTTP/1.1\r\n"
                        b"Host: matrixflow-peer-ollama\r\n"
                        b"Connection: close\r\n\r\n"
                    )
                    response_parts = []
                    response_size = 0
                    with client.open_peer_stream(target_worker_id, "ollama_api", timeout=timeout) as peer:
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
                    peer_ollama_results.append({
                        "target_worker_id": target_worker_id,
                        "http_status": ollama_status,
                        "response_bytes": response_size,
                    })

            result["peer_routes"] = peer_routes
            if len(peer_routes) == 1:
                result["peer_route"] = peer_routes[0]
            if peer_ollama_results:
                result["peer_ollama_results"] = peer_ollama_results
                if len(peer_ollama_results) == 1:
                    result["peer_ollama"] = peer_ollama_results[0]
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
    parser.add_argument("--peer-target-worker-id", action="append", default=None,
                        help="Peer worker ID to verify; repeat for a multi-peer mesh run")
    parser.add_argument("--peer-bytes", type=int, default=262144)
    parser.add_argument("--peer-seed", type=int, default=1)
    parser.add_argument("--test-peer-ollama", action="store_true",
                        help="Also GET /api/tags from the peer's worker-local Ollama service")
    parser.add_argument("--report-file", default=None,
                        help="Write a credential-free JSON qualification report (mode 0600)")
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
    if args.report_file:
        report_path = write_qualification_report(args.report_file, result)
        result["report_file"] = report_path
    print("MATRIXFLOW_MUX_PREFLIGHT_PASS " + json.dumps(result, sort_keys=True))
    if args.peer_target_worker_id:
        print("MATRIXFLOW_PEER_PREFLIGHT_PASS " + json.dumps(result.get("peer_routes", []), sort_keys=True))
        if args.test_peer_ollama:
            print("MATRIXFLOW_PEER_OLLAMA_PREFLIGHT_PASS " + json.dumps(result.get("peer_ollama_results", []), sort_keys=True))


if __name__ == "__main__":
    main()
