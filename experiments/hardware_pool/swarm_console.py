#!/usr/bin/env python3
"""Read-only mobile web console plus persistent eight-worker MatrixFlow pool."""
from __future__ import annotations
import argparse, hmac, json, os, re, threading, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments" / "network_node"))

from pool_manager import HardwarePool
from pool_fabric import PoolBridgeController, task_vectors
from reverse_tcp_bridge import publish_rendezvous
from secure_tls_stream import certificate_sha256

INDEX = ROOT / "docs" / "swarm" / "index.html"
SERVICE_STARTED_AT = time.time()
SERVICE_ENDS_AT = None
SERVICE_STATE_LOCK = threading.Lock()
SERVICE_STATE = {
    "phase": "starting", "http_ready": False, "relay_ready": False,
    "rendezvous_ready": False, "workers_ready": False,
    "tasks_verified": False, "boot_ready": False,
    "expected_workers": 8, "last_error": None,
}


def update_service_state(**values):
    with SERVICE_STATE_LOCK:
        SERVICE_STATE.update(values)


def service_health(manager: HardwarePool, snapshot=None) -> dict:
    """Separate process liveness from end-to-end swarm boot readiness."""
    snap = snapshot if snapshot is not None else manager.snapshot()
    with SERVICE_STATE_LOCK:
        state = dict(SERVICE_STATE)
    pool = snap["pool"]
    registered = len(snap["workers"])
    online = sum(worker["status"] == "online" for worker in snap["workers"])
    control_plane_ready = bool(state["relay_ready"] and state["rendezvous_ready"])
    boot_ready = bool(state["boot_ready"])
    degraded = boot_ready and (
        online < int(state["expected_workers"]) or
        pool["active_online"] < pool["active_capacity"]
    )
    return {
        "ok": state["phase"] != "failed",
        "service": "matrixflow-swarm-deck",
        "phase": state["phase"],
        "ready": boot_ready,
        "control_plane_ready": control_plane_ready,
        "degraded": degraded,
        "checks": {
            "http": bool(state["http_ready"]),
            "relay_listener": bool(state["relay_ready"]),
            "rendezvous_published": bool(state["rendezvous_ready"]),
            "worker_fabric": bool(state["workers_ready"]),
            "startup_tasks": bool(state["tasks_verified"]),
        },
        "workers": {
            "expected": int(state["expected_workers"]),
            "registered": registered,
            "online": online,
        },
        "pool": pool,
        "last_error": state["last_error"],
    }


def read_workspace_info() -> dict:
    """Read the non-secret workspace URL published after the desktop tunnel boots."""
    info_path = os.environ.get("SWARM_WORKSPACE_INFO_FILE", "")
    if not info_path:
        return {"available": False}
    try:
        value = json.loads(Path(info_path).read_text(encoding="utf-8"))
        url = value.get("url") if isinstance(value, dict) else None
        if isinstance(url, str) and url.startswith("https://") and ".trycloudflare.com" in url:
            return {"available": True, "url": url, "kind": "ephemeral"}
    except (OSError, ValueError, TypeError):
        pass
    return {"available": False}

def public_snapshot(manager: HardwarePool) -> dict:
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
            "registered_at": worker["registered_at"],
            "rotation_expires_at": worker["registered_at"] + float(os.getenv("MATRIXFLOW_ROTATION_SECONDS", "3600")),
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
        "controller": {"started_at": SERVICE_STARTED_AT, "ends_at": SERVICE_ENDS_AT, "generation": int(os.getenv("MATRIXFLOW_GENERATION", "1")), "rotation_seconds": int(os.getenv("MATRIXFLOW_ROTATION_SECONDS", "3600"))},
        "health": service_health(manager, snap),
        "pool": snap["pool"],
        "workers": workers,
        "tasks": snap["tasks"],
        "recent_events": snap["recent_events"],
        "services": [],
        "models": [],
        "operator_api": {"enabled": len(os.environ.get("SWARM_OPERATOR_TOKEN", "")) >= 32, "auth": "bearer"},
        "workspace": read_workspace_info()
    }


def make_handler(manager: HardwarePool):
    class Handler(BaseHTTPRequestHandler):
        server_version = "MatrixFlowSwarmDeck/1.0"

        def _headers(self, status=200, content_type="application/json; charset=utf-8"):
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type")
            self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Content-Security-Policy",
                "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
                "connect-src 'self' https:; img-src 'self' data:; object-src 'none'; base-uri 'none'; frame-ancestors 'none'")
            self.end_headers()

        def _json_response(self, status, value):
            raw = json.dumps(value, separators=(",", ":"), sort_keys=True).encode()
            self._headers(status)
            self.wfile.write(raw)

        def _operator_authorized(self):
            expected = os.environ.get("SWARM_OPERATOR_TOKEN", "")
            if len(expected) < 32:
                self._json_response(503, {"error": "operator_api_not_configured"})
                return False
            header = self.headers.get("Authorization", "")
            supplied = header[7:] if header.startswith("Bearer ") else ""
            if not supplied or not hmac.compare_digest(supplied, expected):
                self._json_response(401, {"error": "unauthorized"})
                return False
            return True

        def _read_json_body(self):
            try:
                length = int(self.headers.get("Content-Length", ""))
            except (TypeError, ValueError):
                raise ValueError("Content-Length is required")
            if length < 2 or length > 65536:
                raise ValueError("request body must be 2..65536 bytes")
            if "application/json" not in self.headers.get("Content-Type", "").lower():
                raise ValueError("Content-Type must be application/json")
            value = json.loads(self.rfile.read(length))
            if not isinstance(value, dict):
                raise ValueError("request body must be a JSON object")
            return value

        def _task_api_get(self, path, query):
            if not self._operator_authorized():
                return
            if path == "/api/v1/tasks":
                params = parse_qs(query)
                try:
                    limit = int(params.get("limit", ["25"])[0])
                    status = params.get("status", [None])[0]
                    tasks = manager.list_tasks(limit=limit, status=status)
                except (ValueError, TypeError) as exc:
                    self._json_response(400, {"error": "invalid_query", "detail": str(exc)[:120]})
                    return
                self._json_response(200, {"tasks": tasks, "count": len(tasks)})
                return
            prefix = "/api/v1/tasks/"
            task_id = unquote(path[len(prefix):]) if path.startswith(prefix) else ""
            if not task_id or "/" in task_id:
                self._json_response(404, {"error": "not_found"})
                return
            try:
                self._json_response(200, {"task": manager.task(task_id)})
            except KeyError:
                self._json_response(404, {"error": "task_not_found"})

        def _task_api_post(self):
            if not self._operator_authorized():
                return
            try:
                body = self._read_json_body()
                allowed_fields = {"task_id", "capability", "payload", "max_attempts"}
                if set(body) - allowed_fields:
                    raise ValueError("unsupported request fields")
                capability = body.get("capability")
                payload = body.get("payload", {})
                if not isinstance(payload, dict):
                    raise ValueError("payload must be a JSON object")
                if capability == "fp4.vector_add":
                    if set(payload) != {"a", "b"}:
                        raise ValueError("fp4.vector_add payload requires only arrays a and b")
                    left, right = payload["a"], payload["b"]
                    if not isinstance(left, list) or not isinstance(right, list):
                        raise ValueError("a and b must be arrays")
                    if not left or len(left) != len(right) or len(left) > 8192:
                        raise ValueError("vectors must have equal lengths in 1..8192")
                    if any(type(value) is not int or not 0 <= value <= 15 for value in left + right):
                        raise ValueError("FP4 vector cells must be integers in 0..15")
                elif capability == "system.inspect":
                    if payload:
                        raise ValueError("system.inspect takes an empty payload")
                else:
                    raise ValueError("capability must be fp4.vector_add or system.inspect")
                task_id = body.get("task_id") or ("api-" + uuid.uuid4().hex)
                if (not isinstance(task_id, str) or
                    not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}", task_id)):
                    raise ValueError("task_id must contain 1..128 safe characters")
                max_attempts = body.get("max_attempts", 3)
                if type(max_attempts) is not int or not 1 <= max_attempts <= 5:
                    raise ValueError("max_attempts must be 1..5")
                queued = manager.snapshot()["tasks"].get("queued", 0)
                if queued >= 100:
                    self._json_response(429, {"error": "task_queue_full", "max_queued": 100})
                    return
                task = manager.submit(task_id, capability, payload, max_attempts=max_attempts)
                self._json_response(202, {"accepted": True, "task": task})
            except ValueError as exc:
                status = 409 if "duplicate task_id" in str(exc) else 400
                self._json_response(status, {"error": "invalid_task", "detail": str(exc)[:160]})
            except Exception:
                self._json_response(500, {"error": "task_submission_failed"})

        def do_OPTIONS(self):
            path = urlsplit(self.path).path.rstrip("/") or "/"
            if path == "/api/v1/tasks" or path.startswith("/api/v1/tasks/"):
                self._headers(204)
                return
            self._headers(404, "text/plain; charset=utf-8")

        def do_GET(self):
            # Ignore query strings and harmless trailing slashes so public tunnel
            # requests and browser-added URL suffixes resolve consistently.
            path = urlsplit(self.path).path.rstrip("/") or "/"
            if path == "/api/v1/openapi.json":
                self._json_response(200, {
                    "openapi": "3.0.3",
                    "info": {"title": "MatrixFlow Operator Task API", "version": "1.0.0"},
                    "paths": {
                        "/api/v1/tasks": {
                            "get": {"security": [{"BearerAuth": []}], "summary": "List recent tasks"},
                            "post": {"security": [{"BearerAuth": []}], "summary": "Submit a bounded worker task"},
                        },
                        "/api/v1/tasks/{task_id}": {
                            "get": {"security": [{"BearerAuth": []}], "summary": "Read one task"},
                        },
                    },
                    "components": {"securitySchemes": {"BearerAuth": {
                        "type": "http", "scheme": "bearer"
                    }}},
                    "x-enabled-capabilities": ["fp4.vector_add", "system.inspect"],
                })
                return
            if path == "/api/v1/tasks" or path.startswith("/api/v1/tasks/"):
                self._task_api_get(path, urlsplit(self.path).query)
                return
            if path in ("/api/v1/status", "/api/v1/health"):
                try:
                    data = public_snapshot(manager) if path.endswith("status") else service_health(manager)
                    raw = json.dumps(data, separators=(",", ":"), sort_keys=True).encode()
                    self._headers(200)
                    self.wfile.write(raw)
                except Exception as exc:
                    raw = json.dumps({"error": "status_unavailable", "detail": str(exc)[:160]}).encode()
                    self._headers(503)
                    self.wfile.write(raw)
                return
            # This is a single-page console: serve the dashboard shell for
            # browser routes as well as "/" and "/index.html". Keep unknown API
            # routes as real 404s rather than returning HTML to API clients.
            if not path.startswith("/api/"):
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
            path = urlsplit(self.path).path.rstrip("/") or "/"
            if path == "/api/v1/tasks":
                self._task_api_post()
                return
            self._json_response(405, {"error": "method_not_allowed"})

        def log_message(self, fmt, *args):
            print("SWARM_HTTP " + (fmt % args), flush=True)

    return Handler


def run_service(args) -> int:
    global SERVICE_ENDS_AT
    SERVICE_ENDS_AT = time.time() + args.duration
    workers = tuple(x.strip() for x in args.workers.split(",") if x.strip())
    if len(workers) != 8 or len(set(workers)) != 8:
        raise ValueError("the live swarm console requires exactly eight unique worker IDs")

    with SERVICE_STATE_LOCK:
        SERVICE_STATE.clear()
        SERVICE_STATE.update({
            "phase": "starting", "http_ready": False, "relay_ready": False,
            "rendezvous_ready": False, "workers_ready": False,
            "tasks_verified": False, "boot_ready": False,
            "expected_workers": len(workers), "last_error": None,
        })

    manager = HardwarePool(args.database, active_capacity=4, standby_capacity=4,
                           heartbeat_timeout=args.heartbeat_timeout,
                           lease_seconds=args.lease_seconds)
    httpd = ThreadingHTTPServer((args.bind, args.web_port), make_handler(manager))
    httpd.daemon_threads = True
    http_thread = threading.Thread(target=httpd.serve_forever, name="swarm-web", daemon=True)
    controller = None

    try:
        http_thread.start()
        update_service_state(phase="http_ready", http_ready=True)
        print("MATRIXFLOW_SWARM_HTTP_READY", json.dumps({
            "bind": args.bind, "port": args.web_port
        }), flush=True)

        routes = {worker: next(other for other in workers if other != worker) for worker in workers}
        controller = PoolBridgeController(
            list(workers), args.repo, args.run_id, args.branch, args.head_sha,
            certfile=args.tls_cert, keyfile=args.tls_key, source_workers=list(workers),
            routes=routes, expected_reports=1, auth_validator=None, bind="127.0.0.1",
            port=args.relay_port, manager=manager, registered_event=threading.Event(),
            registration_lock=threading.Lock())
        controller.start()
        update_service_state(phase="relay_ready", relay_ready=True)
        print("MATRIXFLOW_SWARM_RELAY_LISTENER_READY", json.dumps({
            "bind": "127.0.0.1", "port": controller.port
        }), flush=True)

        publish_rendezvous(
            args.relay_url, args.github_token, args.repo, args.run_id, args.issue_number,
            list(workers), args.duration + args.timeout + 180, args.branch, args.head_sha,
            tls_fingerprint=certificate_sha256(args.tls_cert), generation=args.generation)
        update_service_state(phase="rendezvous_ready", rendezvous_ready=True)
        print("MATRIXFLOW_SWARM_RENDEZVOUS_PUBLISHED", json.dumps({
            "generation": args.generation, "expected_workers": len(workers)
        }), flush=True)

        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            snap = manager.snapshot()
            if (len(snap["workers"]) == len(workers) and
                snap["pool"]["active_online"] == 4 and
                snap["pool"]["standby_online"] == 4):
                break
            time.sleep(.5)
        else:
            raise TimeoutError(
                "worker fabric did not reach eight registered workers with 4 active + 4 standby")

        update_service_state(phase="workers_ready", workers_ready=True)
        print("MATRIXFLOW_SWARM_EIGHT_WORKERS_ONLINE", json.dumps(manager.snapshot()["pool"]), flush=True)

        # Prove authenticated worker RPC, queue leasing, execution and result
        # return before the public dashboard is advertised as ready.
        prefix = "swarm-" + str(args.run_id)
        startup_tasks = []
        for index in range(4):
            payload = task_vectors(index + 31)
            task_id = f"{prefix}-fp4-{index + 1}"
            manager.submit(task_id, "fp4.vector_add", payload, max_attempts=3)
            startup_tasks.append((task_id, payload["expected_sha256"]))

        task_deadline = time.monotonic() + args.startup_task_timeout
        while time.monotonic() < task_deadline:
            observed = [manager.task(task_id) for task_id, _ in startup_tasks]
            failed = [task["task_id"] for task in observed if task["status"] == "failed"]
            if failed:
                raise RuntimeError("startup FP4 tasks exhausted retries: " + ", ".join(failed))
            if all(task["status"] == "completed" for task in observed):
                for task, (_, expected_sha256) in zip(observed, startup_tasks):
                    actual = (task["result"] or {}).get("output", {}).get("sha256")
                    if actual != expected_sha256:
                        raise AssertionError(
                            f"startup task {task['task_id']} digest mismatch: {actual} != {expected_sha256}")
                break
            time.sleep(.25)
        else:
            summary = {task["task_id"]: task["status"] for task in
                       [manager.task(task_id) for task_id, _ in startup_tasks]}
            raise TimeoutError("startup FP4 task verification timed out: " + json.dumps(summary))

        update_service_state(phase="ready", tasks_verified=True, boot_ready=True)
        print("MATRIXFLOW_SWARM_BOOT_PASS", json.dumps({
            "pool": manager.snapshot()["pool"],
            "startup_tasks": [task_id for task_id, _ in startup_tasks],
            "verified_sha256": [digest for _, digest in startup_tasks],
        }, sort_keys=True), flush=True)

        end = time.monotonic() + args.duration
        next_report = 0.0
        while time.monotonic() < end:
            now = time.monotonic()
            state = manager.snapshot()
            health = service_health(manager, state)
            if now >= next_report:
                print("MATRIXFLOW_SWARM_HEARTBEAT", json.dumps({
                    "phase": health["phase"], "degraded": health["degraded"],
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
    except Exception as exc:
        update_service_state(phase="failed", boot_ready=False,
                             last_error=f"{type(exc).__name__}: {str(exc)[:240]}")
        print("MATRIXFLOW_SWARM_BOOT_FAILED", json.dumps({
            "error": type(exc).__name__, "detail": str(exc)[:512]
        }), flush=True)
        raise
    finally:
        if controller is not None:
            controller.close()
        httpd.shutdown()
        http_thread.join(timeout=5)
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
    parser.add_argument("--repo", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--branch", required=True)
    parser.add_argument("--head-sha", required=True)
    parser.add_argument("--issue-number", type=int, default=526)
    parser.add_argument("--generation", type=int, default=1)
    parser.add_argument("--workers", default=",".join(f"pool-worker-{i}" for i in range(1, 9)))
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--duration", type=int, default=1800)
    parser.add_argument("--startup-task-timeout", type=int, default=180)
    parser.add_argument("--heartbeat-timeout", type=float, default=18)
    parser.add_argument("--lease-seconds", type=float, default=45)
    args = parser.parse_args()
    raise SystemExit(run_service(args))


if __name__ == "__main__":
    main()
