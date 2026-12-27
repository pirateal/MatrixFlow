#!/usr/bin/env python3
"""Authenticated RDMA rendezvous broker; metadata only, never an RDMA relay."""
from __future__ import annotations

import argparse
import ipaddress
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

PAIR_GROUPS = tuple([f"x86_64_{i}" for i in range(4)] +
                    [f"aarch64_{i}" for i in range(4)])
GROUPS = PAIR_GROUPS + ("roce_fabric",)


class RDMABroker:
    def __init__(self, secret: str):
        self.secret = secret
        self.lock = threading.Lock()
        self.servers: dict[str, dict[str, Any]] = {}
        self.clients: dict[str, dict[str, Any]] = {}
        self.results: dict[str, dict[str, Any]] = {}
        self.fabric_servers: list[dict[str, Any]] = []
        self.fabric_clients: dict[str, dict[str, Any]] = {}
        self.fabric_results: list[dict[str, Any]] = []

    @staticmethod
    def valid_private_ip(value: Any) -> bool:
        try:
            ip = ipaddress.ip_address(str(value))
            return ip.version == 4 and ip.is_private and not ip.is_loopback and not ip.is_link_local
        except ValueError:
            return False

    @staticmethod
    def _base_row(group: str, profile: dict[str, Any]) -> dict[str, Any]:
        return {
            "worker_id": str(profile.get("worker_id", "")),
            "architecture": str(profile.get("architecture") or "")[:32],
            "device_family": str(profile.get("device_family") or "")[:16],
            "group": group,
            "device": str(profile.get("device") or "")[:40],
            "kernel_driver": str(profile.get("kernel_driver") or "")[:40],
            "local_state": str(profile.get("local_state") or "")[:80],
            "provider_ready": bool(profile.get("provider_ready")),
            "gid_type": str(profile.get("gid_type") or "")[:40],
            "gid_index": profile.get("gid_index"),
            "gid_address_family": str(profile.get("gid_address_family") or "")[:24],
            "netdev": str(profile.get("netdev") or "")[:40],
            "perftest_version": str(profile.get("perftest_version") or "")[:80],
            "registered_unix": time.time(),
        }

    def register(self, role: str, group: str, profile: dict[str, Any]) -> tuple[bool, str]:
        if role not in ("server", "client") or group not in GROUPS:
            return False, "invalid_role_or_group"
        row = self._base_row(group, profile)
        worker_id = row["worker_id"]
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,100}", worker_id):
            return False, "invalid_worker_id"

        if role == "server":
            private_ip = profile.get("private_ip")
            if not self.valid_private_ip(private_ip):
                return False, "server_must_register_rfc1918_ipv4"
            try:
                port = int(profile.get("port", 18515))
                gid_index = int(profile.get("gid_index", -1))
            except (TypeError, ValueError):
                return False, "invalid_rdma_port_or_gid_index"
            if not 1024 <= port <= 65535 or not 0 <= gid_index <= 4096:
                return False, "invalid_rdma_port_or_gid_index"
            if not row["provider_ready"] or not row["device"]:
                return False, "server_provider_not_ready"
            row.update({"private_ip": str(private_ip), "port": port,
                        "gid_index": gid_index, "claimed_by": None, "result": None})
            with self.lock:
                if group == "roce_fabric":
                    if not any(s["worker_id"] == worker_id for s in self.fabric_servers):
                        self.fabric_servers.append(row)
                else:
                    self.servers[group] = row
        else:
            row["role"] = "client"
            with self.lock:
                if group == "roce_fabric":
                    self.fabric_clients[worker_id] = row
                else:
                    self.clients[group] = row
        return True, "registered"

    def get_peer(self, group: str, client_worker_id: str | None = None) -> dict[str, Any] | None:
        with self.lock:
            if group == "roce_fabric":
                if not client_worker_id:
                    return None
                client = self.fabric_clients.get(client_worker_id)
                if not client or not client.get("provider_ready"):
                    return None
                # Reserve one unique, ready server for this client. This allows
                # x86-64 clients to pair with ARM64 servers and vice versa.
                for server in self.fabric_servers:
                    if server.get("claimed_by") is None and server["worker_id"] != client_worker_id:
                        server["claimed_by"] = client_worker_id
                        return dict(server)
                return None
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
            "role": str(result.get("role") or "")[:12],
            "worker_id": str(result.get("worker_id", ""))[:100],
            "server_worker_id": str(result.get("server_worker_id") or "")[:100],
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
            if group == "roce_fabric":
                self.fabric_results = [
                    x for x in self.fabric_results if x.get("worker_id") != safe["worker_id"]
                ]
                self.fabric_results.append(safe)
                for server in self.fabric_servers:
                    if server["worker_id"] == safe["server_worker_id"]:
                        server["result"] = safe
                return True
            self.results[group] = safe
        return True

    def status(self) -> dict[str, Any]:
        with self.lock:
            groups: dict[str, Any] = {}
            for group in PAIR_GROUPS:
                server = self.servers.get(group)
                client = self.clients.get(group)
                groups[group] = {
                    "server_registered": bool(server),
                    "server_worker": server.get("worker_id") if server else None,
                    "server_device": server.get("device") if server else None,
                    "server_local_provider_ready": server.get("provider_ready") if server else None,
                    "private_endpoint_present": bool(server and server.get("private_ip")),
                    "client_registered": bool(client),
                    "client_worker": client.get("worker_id") if client else None,
                    "result": self.results.get(group),
                }
            groups["roce_fabric"] = {
                "server_count": len(self.fabric_servers),
                "server_workers": [
                    {"worker_id": s["worker_id"], "architecture": s["architecture"],
                     "device": s["device"], "gid_type": s["gid_type"],
                     "claimed": bool(s.get("claimed_by"))}
                    for s in self.fabric_servers
                ],
                "client_count": len(self.fabric_clients),
                "client_workers": [
                    {"worker_id": c["worker_id"], "architecture": c["architecture"],
                     "device": c["device"], "provider_ready": c["provider_ready"]}
                    for c in self.fabric_clients.values()
                ],
                "results": list(self.fabric_results),
            }
            return {"status": "ready", "groups": groups}

    def report(self) -> str:
        state = self.status()
        fabric = state["groups"]["roce_fabric"]
        server_by_id = {s["worker_id"]: s for s in self.fabric_servers}
        lines = [
            "# MatrixFlow MHRF Phase 2 — dynamic cross-architecture RDMA qualification",
            "",
            "The rendezvous broker exchanged metadata only. Successful RDMA data transfers ran directly between the selected worker private endpoints.",
            "",
            "| Client worker | Client device | Server worker | Server architecture | Server device | Result | Bandwidth (Gb/s) |",
            "|---|---|---|---|---|---|---:|",
        ]
        for result in fabric["results"]:
            server = server_by_id.get(result.get("server_worker_id"), {})
            lines.append(
                f"| {result.get('worker_id') or 'n/a'} | {result.get('device') or 'n/a'} | "
                f"{server.get('worker_id') or 'n/a'} | {server.get('architecture') or 'n/a'} | "
                f"{server.get('device') or 'n/a'} | {result.get('status')} | "
                f"{result.get('bandwidth_gbps') if result.get('bandwidth_gbps') is not None else 'n/a'} |"
            )
            if result.get("error"):
                safe_error = result["error"].replace("|", "/").replace("\n", " ")
                lines.extend(["", f"**{result.get('worker_id')} diagnostic:** {safe_error}"])
        lines.extend([
            "",
            f"- Ready server registrations: {fabric['server_count']}",
            f"- Client registrations: {fabric['client_count']}",
            f"- Client results collected: {len(fabric['results'])}",
            "",
            "## Interpretation",
            "",
            "- LOCAL_RDMA_READY means the worker kernel device, libibverbs provider, active port, usable GID and perftest executable were detected.",
            "- RDMA_WRITE_PASS means perftest completed an actual RDMA WRITE and reported bandwidth.",
            "- PRIVATE_PATH_UNREACHABLE means the client could not use the server's direct private endpoint; it does not prove the local HCA is defective.",
            "- RDMA_CM_FAILED or PERFTEST_FAILED means the direct RDMA-CM/perftest attempt did not complete; inspect worker logs.",
            "- The Cloudflare tunnel is metadata-only and is never used as the RDMA data path.",
            "- GitHub-hosted VMs are ephemeral; a successful result demonstrates a transient peer pair, not a persistent fabric.",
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
            parsed = urlsplit(self.path)
            if parsed.path in ("/health", "/status"):
                self._send(200, broker.status())
                return
            if parsed.path == "/report":
                self._send(200, {"markdown": broker.report()})
                return
            match = re.fullmatch(r"/peer/(roce_fabric|x86_64_[0-3]|aarch64_[0-3])", parsed.path)
            if match:
                client_id = parse_qs(parsed.query).get("worker_id", [None])[0]
                peer = broker.get_peer(match.group(1), client_id)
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
                match = re.fullmatch(r"/register/(server|client)/(roce_fabric|x86_64_[0-3]|aarch64_[0-3])", self.path)
                if match:
                    ok, reason = broker.register(match.group(1), match.group(2), data)
                    self._send(200 if ok else 409, {"accepted": ok, "reason": reason})
                    return
                match = re.fullmatch(r"/result/(roce_fabric|x86_64_[0-3]|aarch64_[0-3])", self.path)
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
