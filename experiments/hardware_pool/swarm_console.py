#!/usr/bin/env python3
"""Read-only mobile web console plus persistent eight-worker MatrixFlow pool."""
from __future__ import annotations
import argparse, json, os, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "network_node"))

from pool_manager import HardwarePool
from github_state_store import GitHubBranchStore
from pool_fabric import PoolBridgeController, task_vectors
from reverse_tcp_bridge import publish_rendezvous
from secure_tls_stream import certificate_sha256

INDEX = ROOT / "docs" / "swarm" / "index.html"


def public_snapshot(manager: HardwarePool, storage_info: dict | None = None) -> dict:
    """Return only deliberately public, non-secret worker resource metadata."""
    snap = manager.snapshot()
    workers = []
    for worker in snap["workers"]:
        inv = worker.get("inventory") or {}
        cpu = inv.get("cpu") or {}
        mem = inv.get("memory") or {}
        storage = inv.get("storage") or {}
        accelerators = inv.get("accelerators") or {}
        workers.append({
            "worker_id": worker["worker_id"],
            "status": worker["status"],
            "role": worker["role"],
            "architecture": worker["architecture"],
            "capabilities": worker.get("capabilities", []),
            "last_seen": worker["last_seen"],
            "inventory": {
                "os": {"system": (inv.get("os") or {}).get("system"),
                       "platform": (inv.get("os") or {}).get("platform")},
                "cpu": {"model": cpu.get("model"),
                        "architecture": cpu.get("architecture"),
                        "logical_cpus": cpu.get("logical_cpus"),
                        "cache": [{"level": c.get("level"), "type": c.get("type"),
                                   "size": c.get("size"), "size_bytes": c.get("size_bytes")}
                                  for c in cpu.get("cache", [])]},
                "memory": {"memtotal_bytes": mem.get("memtotal_bytes"),
                           "memavailable_bytes": mem.get("memavailable_bytes")},
                "storage": {"root_total_bytes": storage.get("root_total_bytes"),
                            "root_free_bytes": storage.get("root_free_bytes")},
                "accelerators": {"nvidia_smi_available": accelerators.get("nvidia_smi_available", False)}
            }
        })
    return {
        "generated_at": time.time(),
        "pool": snap["pool"],
        "workers": workers,
        "tasks": snap["tasks"],
        "recent_events": snap["recent_events"],
        "services": [],
        "models": [],
        "storage": storage_info or {"configured": False}
    }


def make_handler(manager: HardwarePool, storage_info: dict | None = None):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MatrixFlowSwarmDeck/1.0"

        def _headers(self, status=200, content_type="application/json; charset=utf-8"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Content-Security-Policy",
                "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                "connect-src 'self' https:; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()

        def do_GET(self):
            if self.path in ("/api/v1/status", "/api/v1/health", "/api/v1/storage"):
                try:
                    data = public_snapshot(manager, storage_info) if self.path.endswith("status") else (
                        {"ok": True, "service": "matrixflow-swarm-deck", "read_only": True}
                        if self.path.endswith("health") else {"storage": storage_info or {"configured": False}})
                    raw = json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
                    self._headers(200)
                    self.wfile.write(raw)
                except Exception as exc:
                    raw = json.dumps({"error": "status_unavailable", "detail": str(exc)[:160]}).encode()
                    self._headers(503)
                    self.wfile.write(raw)
                return
            if self.path in ("/", "/index.html"):
                try:
                    raw = INDEX.read_bytes()
                except OSError:
                    self._headers(503, "text/plain; charset=utf-8")
                    self.wfile.write(b"MatrixFlow dashboard asset unavailable")
                    return
                self._headers(200, "text/html; charset=utf-8")
                self.wfile.write(raw)
                return
            self._headers(404, "text/plain; charset=utf-8")
            self.wfile.write(b"Not found")

        def do_POST(self):
            self._headers(405, "application/json; charset=utf-8")
            self.wfile.write(b'{"error":"read_only_console"}')

        def log_message(self, fmt, *args):
            print("SWARM_HTTP " + (fmt % args), flush=True)

    return Handler


def run_service(args) -> int:
    workers = tuple(x.strip() for x in args.workers.split(",") if x.strip())
    if len(workers) != 8 or len(set(workers)) != 8:
        raise ValueError("the live swarm console requires exactly eight unique worker IDs")
    manager = HardwarePool(args.database, active_capacity=4, standby_capacity=4,
                           heartbeat_timeout=args.heartbeat_timeout,
                           lease_seconds=args.lease_seconds)
    state_store = GitHubBranchStore(args.state_token or args.github_token, args.state_repository or args.repo,
        primary=args.state_primary_branch, mirror=args.state_mirror_branch)
    state_bootstrap = state_store.bootstrap()
    seeded = 0
    if args.seed_config_dir:
        seed_root = Path(args.seed_config_dir).resolve()
        if not seed_root.is_dir():
            raise ValueError("--seed-config-dir must name an existing directory")
        for item in sorted(seed_root.rglob("*")):
            if not item.is_file() or item.is_symlink():
                continue
            relative = item.relative_to(seed_root).as_posix()
            lower = relative.lower()
            if any(part in (".git", ".ssh", "__pycache__") for part in Path(relative).parts) or lower.endswith((".pem", ".key", ".p12", ".pfx")) or any(x in Path(relative).name.lower() for x in ("secret", "token", "credential")) or Path(relative).name.startswith(".env"):
                continue
            raw = item.read_bytes()
            if len(raw) > 40 * 1024:
                raise ValueError("seed configuration exceeds 40 KiB: " + relative)
            state_store.put(args.seed_config_prefix.rstrip("/") + "/" + relative, raw)
            seeded += 1
    storage_info = {"configured": True, "backend": "github-branches", "repository": args.state_repository or args.repo,
                    "replicas": list(state_store.branches), "replica_count": 2, "seeded_files": seeded, "bootstrap": state_bootstrap}
    httpd = ThreadingHTTPServer((args.bind, args.web_port), make_handler(manager, storage_info))
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, name="swarm-web", daemon=True).start()

    routes = {worker: next(other for other in workers if other != worker) for worker in workers}
    controller = PoolBridgeController(
        list(workers), args.repo, args.run_id, args.branch, args.head_sha,
        certfile=args.tls_cert, keyfile=args.tls_key, source_workers=list(workers),
        routes=routes, expected_reports=1, auth_validator=None, bind="127.0.0.1",
        port=args.relay_port, manager=manager, registered_event=threading.Event(),
        registration_lock=threading.Lock(), state_store=state_store)
    controller.start()
    publish_rendezvous(
        args.relay_url, args.github_token, args.repo, args.run_id, args.issue_number,
        list(workers), args.duration + 180, args.branch, args.head_sha,
        tls_fingerprint=certificate_sha256(args.tls_cert), generation=args.generation)
    print("MATRIXFLOW_SWARM_DASHBOARD_READY", json.dumps({
        "web_port": args.web_port, "relay_port": args.relay_port,
        "workers": list(workers), "active_capacity": 4, "standby_capacity": 4,
        "read_only_web_api": True, "storage": storage_info, "duration_seconds": args.duration
    }), flush=True)

    try:
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            snap = manager.snapshot()
            if (len(snap["workers"]) == 8 and
                snap["pool"]["active_online"] == 4 and
                snap["pool"]["standby_online"] == 4):
                break
            time.sleep(.5)
        else:
            raise TimeoutError("all eight authenticated workers did not register")
        print("MATRIXFLOW_SWARM_EIGHT_WORKERS_ONLINE", json.dumps(manager.snapshot()["pool"]), flush=True)

        # Submit four bounded FP4 vector-add jobs through the real SQLite lease
        # manager. The authenticated workers claim and execute these normally.
        prefix = "swarm-" + str(args.run_id)
        for index in range(4):
            payload = task_vectors(index + 31)
            manager.submit(f"{prefix}-fp4-{index + 1}", "fp4.vector_add", payload, max_attempts=3)

        end = time.monotonic() + args.duration
        next_report = 0.0
        while time.monotonic() < end:
            now = time.monotonic()
            state = manager.snapshot()
            if now >= next_report:
                print("MATRIXFLOW_SWARM_HEARTBEAT", json.dumps({
                    "pool": state["pool"], "tasks": state["tasks"],
                    "workers": [{"id": w["worker_id"], "role": w["role"], "status": w["status"]}
                                for w in state["workers"]]
                }), flush=True)
                next_report = now + 30
            time.sleep(2)
        final = manager.snapshot()
        print("MATRIXFLOW_SWARM_CONSOLE_FINISHED", json.dumps({
            "pool": final["pool"], "tasks": final["tasks"]
        }), flush=True)
        return 0
    finally:
        controller.close()
        httpd.shutdown()
        httpd.server_close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", default="matrixflow-swarm.sqlite3")
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--web-port", type=int, default=8080)
    parser.add_argument("--relay-port", type=int, default=8765)
    parser.add_argument("--relay-url", required=True)
    parser.add_argument("--tls-cert", required=True)
    parser.add_argument("--tls-key", required=True)
    parser.add_argument("--github-token", required=True)
    parser.add_argument("--state-repository", default=os.getenv("MATRIXFLOW_STATE_REPOSITORY"))
    parser.add_argument("--state-token", default=os.getenv("MATRIXFLOW_STATE_TOKEN"))
    parser.add_argument("--state-primary-branch", default=os.getenv("MATRIXFLOW_STATE_PRIMARY_BRANCH", "matrixflow-state-primary"))
    parser.add_argument("--state-mirror-branch", default=os.getenv("MATRIXFLOW_STATE_MIRROR_BRANCH", "matrixflow-state-mirror"))
    parser.add_argument("--seed-config-dir", default="experiments/hardware_pool/swarm-config")
    parser.add_argument("--seed-config-prefix", default="swarm/config/")
    parser.add_argument("--repo", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--branch", required=True)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--issue-number", type=int, default=526)
    parser.add_argument("--generation", type=int, default=1)
    parser.add_argument("--workers", default=",".join(f"pool-worker-{i}" for i in range(1, 9)))
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--duration", type=int, default=1800)
    parser.add_argument("--heartbeat-timeout", type=float, default=18)
    parser.add_argument("--lease-seconds", type=float, default=45)
    args = parser.parse_args()
    raise SystemExit(run_service(args))


if __name__ == "__main__":
    main()
