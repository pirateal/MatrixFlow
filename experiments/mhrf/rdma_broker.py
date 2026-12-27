#!/usr/bin/env python3
"""Short-lived, authenticated rendezvous broker for two-worker RDMA tests.

The broker carries endpoint metadata and result status only. It never proxies
RDMA packets and never counts its Cloudflare tunnel as an RDMA data path.
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


GROUPS = tuple(
    [f"x86_64_{index}" for index in range(4)]
    + [f"aarch64_{index}" for index in range(4)]
)


class RDMABroker:
    def __init__(self, secret: str):
        self.secret = secret
        self.lock = threading.Lock()
        self.servers: dict[str, dict[str, Any]] = {}
        self.clients: dict[str, dict[str, Any]] = {}
        self.results: dict[str, dict[str, Any]] = {}

    @staticmethod
    def valid_private_ip(value: Any) -> bool:
        try:
            ip = ipaddress.ip_address(str(value))
            return ip.version == 4 and ip.is_private and not ip.is_loopback and not ip.is_link_local
        except ValueError:
            return False

    def register(self, role: str, group: str, profile: dict[str, Any]) -> tuple[bool, str]:
        if role not in ("server", "client") or group not in GROUPS:
            return False, "invalid_role_or_group"
        worker_id = str(profile.get("worker_id", ""))
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", worker_id):
            return False, "invalid_worker_id"
        row = {
            "worker_id": worker_id,
            "architecture": group,
            "device": str(profile.get("device") or "")[:40],
            "kernel_driver": str(profile.get("kernel_driver") or "")[:40],
            "local_state": str(profile.get("local_state") or "")[:80],
            "provider_ready": bool(profile.get("provider_ready")),
            "gid_type": str(profile.get("gid_type") or "")[:40],
            "netdev": str(profile.get("netdev") or "")[:40],
            "perftest_version": str(profile.get("perftest_version") or "")[:80],
            "registered_unix": time.time(),
        }
        if role == "server":
            private_ip = profile.get("private_ip")
            if not self.valid_private_ip(private_ip):
                return False, "server_must_register_rfc1918_ipv4"
            try:
                port = int(profile.get("port", 18515))
            except (TypeError, ValueError):
                return False, "invalid_rdma_cm_port"
            if not 1024 <= port <= 65535:
                return False, "invalid_rdma_cm_port"
            if not row["provider_ready"] or not row["device"]:
                return False, "server_provider_not_ready"
            row["private_ip"] = str(private_ip)
            row["port"] = port
            row["gid_index"] = int(profile.get("gid_index", -1))
            if row["gid_index"] < 0 or row["gid_index"] > 4096:
                return False, "invalid_gid_index"
            with self.lock:
                self.servers[group] = row
        else:
            with self.lock:
                self.clients[group] = row
        return True, "registered"

    def get_peer(self, group: str) -> dict[str, Any] | None:
        with self.lock:
            server = self.servers.get(group)
            return dict(server) if server else None

    def add_result(self, group: str, result: dict[str, Any]) -> bool:
        if group not in GROUPS:
            return False
        status = str(result.get("status", "unknown"))
        allowed = {
            "RDMA_WRITE_PASS", "PRIVATE_PATH_UNREACHABLE", "CLIENT_PROVIDER_UNAVAILABLE",
            "SERVER_PROVIDER_UNAVAILABLE", "RDMA_CM_FAILED", "PERFTEST_FAILED",
            "SERVER_NOT_FOUND", "LOCAL_PREFLIGHT_FAILED",
        }
        if status not in allowed:
            return False
        safe = {
            "status": status,
            "worker_id": str(result.get("worker_id", ""))[:100],
            "device": str(result.get("device", ""))[:40],
            "gid_type": str(result.get("gid_type", ""))[:40],
            "tcp_private_path": str(result.get("tcp_private_path", ""))[:40],
            "perftest_returncode": result.get("perftest_returncode"),
            "bandwidth_gbps": result.get("bandwidth_gbps"),
            "duration_seconds": result.get("duration_seconds"),
            "error": str(result.get("error", ""))[:500],
            "completed_unix": time.time(),
        }
        with self.lock:
            self.results[group] = safe
        return True

    def status(self) -> dict[str, Any]:
        with self.lock:
            result: dict[str, Any] = {"status": "ready", "groups": {}}
            for group in GROUPS:
                server = self.servers.get(group)
                client = self.clients.get(group)
                result["groups"][group] = {
                    "server_registered": bool(server),
                    "server_worker": server.get("worker_id") if server else None,
                    "server_device": server.get("device") if server else None,
                    "server_local_provider_ready": server.get("provider_ready") if server else None,
                    "private_endpoint_present": bool(server and server.get("private_ip")),
                    "client_registered": bool(client),
                    "client_worker": client.get("worker_id") if client else None,
                    "result": self.results.get(group),
                }
            return result

    def report(self) -> str:
        state = self.status()
        lines = [
            "# MatrixFlow MHRF Phase 2 — two-worker RDMA qualification",
            "",
            "The rendezvous broker carried metadata only. The RDMA test, when passed, ran directly between two worker private endpoints.",
            "",
            "| Worker pool | Server | Device | Server verbs ready | Client | Private path / RDMA status | Bandwidth (Gb/s) |",
            "|---|---|---|---|---|---|---:|",
        ]
        for group in GROUPS:
            row = state["groups"][group]
            result = row.get("result") or {}
            lines.append(
                f"| {group} | {row.get('server_worker') or 'n/a'} | "
                f"{row.get('server_device') or 'n/a'} | "
                f"{'yes' if row.get('server_local_provider_ready') else 'no'} | "
                f"{row.get('client_worker') or 'n/a'} | "
                f"{result.get('status') or 'pending'} | "
                f"{result.get('bandwidth_gbps') if result.get('bandwidth_gbps') is not None else 'n/a'} |"
            )
            if result.get("error"):
                safe_error = result["error"].replace("|", "/").replace("\n", " ")
                lines.extend(["", f"**{group} diagnostic:** {safe_error}"])
        lines.extend([
            "",
            "## Interpretation",
            "",
            "- LOCAL_RDMA_READY means the worker kernel device, libibverbs provider, active port, GID table and perftest executable were all detected.",
            "- RDMA_WRITE_PASS is emitted only when the client perftest exits successfully and reports a measured RDMA WRITE bandwidth result.",
            "- PRIVATE_PATH_UNREACHABLE means the second worker could not establish the direct private endpoint path; it does not prove the local HCA/provider is defective.",
            "- RDMA_CM_FAILED or PERFTEST_FAILED means the direct-path attempt did not complete; inspect worker logs and provider details.",
            "- The Cloudflare tunnel is exclusively control-plane rendezvous. It is not used for RDMA data.",
            "- GitHub-hosted workers are ephemeral. A successful test demonstrates a transient peer path, not permanent worker allocation or guaranteed repeatability.",
            "",
        ])
        return "\n".join(lines)


def handler_for(broker: RDMABroker):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MHRFRDMABroker/1.0"

        def _send(self, status: int, payload: dict[str, Any]):
            body = json.dumps(payload, separators=(",", ":")).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _auth(self) -> bool:
            return self.headers.get("Authorization", "") == f"Bearer {broker.secret}"

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0"))
            if length <= 0 or length > 65536:
                raise ValueError("JSON body size out of bounds")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("JSON object required")
            return data

        def do_GET(self):
            if not self._auth():
                self._send(403, {"error": "forbidden"})
                return
            if self.path in ("/health", "/status"):
                self._send(200, broker.status())
                return
            if self.path == "/report":
                self._send(200, {"markdown": broker.report()})
                return
            match = re.fullmatch(r"/peer/(x86_64_[0-3]|aarch64_[0-3])", self.path)
            if match:
                peer = broker.get_peer(match.group(1))
                if not peer:
                    self._send(404, {"ready": False})
                    return
                self._send(200, {"ready": True, "peer": peer})
                return
            self._send(404, {"error": "not_found"})

        def do_POST(self):
            if not self._auth():
                self._send(403, {"error": "forbidden"})
                return
            try:
                data = self._read_json()
                match = re.fullmatch(r"/register/(server|client)/(x86_64_[0-3]|aarch64_[0-3])", self.path)
                if match:
                    ok, reason = broker.register(match.group(1), match.group(2), data)
                    self._send(200 if ok else 409, {"accepted": ok, "reason": reason})
                    return
                match = re.fullmatch(r"/result/(x86_64_[0-3]|aarch64_[0-3])", self.path)
                if match:
                    ok = broker.add_result(match.group(1), data)
                    self._send(200 if ok else 400, {"accepted": ok})
                    return
            except Exception as exc:
                self._send(400, {"error": str(exc)[:300]})
                return
            self._send(404, {"error": "not_found"})

        def log_message(self, fmt, *args):
            print("MHRF_RDMA_BROKER " + (fmt % args), flush=True)

    return Handler


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--secret", required=True)
    parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()
    broker = RDMABroker(args.secret)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), handler_for(broker))
    server.daemon_threads = True
    print("MHRF_RDMA_BROKER_READY", flush=True)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
