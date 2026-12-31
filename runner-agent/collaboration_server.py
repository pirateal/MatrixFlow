#!/usr/bin/env python3
"""Run-scoped, OIDC-admitted MatrixFlow collaboration coordinator.

Each agent is admitted using a GitHub Actions OIDC assertion that is checked
against the exact repository, workflow, run, attempt and active matrix job.
The coordinator issues a role-scoped HMAC session. Requests are signed,
timestamped and replay-protected. A supervisor enforces leases and deadlines.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import pathlib
import secrets
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlsplit

ROOT = pathlib.Path(os.environ.get("MATRIXFLOW_SHARED_DIR", "shared-workspace")).resolve()
ROOT.mkdir(parents=True, exist_ok=True)
ADMIN_TOKEN = os.environ["MATRIXFLOW_ADMIN_TOKEN"]
REPOSITORY = os.environ["MATRIXFLOW_REPOSITORY"]
RUN_ID = str(os.environ["MATRIXFLOW_RUN_ID"])
RUN_ATTEMPT = str(os.environ["MATRIXFLOW_RUN_ATTEMPT"])
REF = os.environ["MATRIXFLOW_REF"]
SHA = os.environ["MATRIXFLOW_SHA"]
WORKFLOW_REF = os.environ["MATRIXFLOW_WORKFLOW_REF"]
GITHUB_TOKEN = os.environ["MATRIXFLOW_GITHUB_TOKEN"]
EXPECTED = tuple(sorted(x.strip() for x in os.environ.get("MATRIXFLOW_EXPECTED_AGENTS", "01,02,03,04").split(",") if x.strip()))
OIDC_AUDIENCE = "matrixflow-agent-collab"
HEARTBEAT_TTL = int(os.environ.get("MATRIXFLOW_HEARTBEAT_TTL", "45"))
STARTUP_TIMEOUT = int(os.environ.get("MATRIXFLOW_STARTUP_TIMEOUT", "480"))
WAIT_TIMEOUT = int(os.environ.get("MATRIXFLOW_WAIT_TIMEOUT", "300"))
STATE_TIMEOUT = int(os.environ.get("MATRIXFLOW_STATE_TIMEOUT", "900"))
RUN_TIMEOUT = int(os.environ.get("MATRIXFLOW_RUN_TIMEOUT", "1800"))

try:
    import jwt
    _JWKS = jwt.PyJWKClient("https://token.actions.githubusercontent.com/.well-known/jwks")
except ImportError as exc:
    raise RuntimeError("PyJWT[crypto] must be installed before the coordinator starts") from exc


def _verify_oidc(token: str) -> dict:
    """Verify GitHub's signed OIDC token and bind it to this exact run."""
    try:
        key = _JWKS.get_signing_key_from_jwt(token).key
        claims = jwt.decode(
            token,
            key,
            algorithms=["RS256"],
            audience=OIDC_AUDIENCE,
            issuer="https://token.actions.githubusercontent.com",
            options={"require": ["exp", "iat", "iss", "sub"]},
        )
    except Exception as exc:
        raise PermissionError("GitHub Actions OIDC assertion is invalid or expired") from exc

    expected_claims = {
        "repository": REPOSITORY,
        "run_id": RUN_ID,
        "run_attempt": RUN_ATTEMPT,
        "ref": REF,
        "sha": SHA,
        "workflow_ref": WORKFLOW_REF,
    }
    for key_name, expected_value in expected_claims.items():
        if str(claims.get(key_name, "")) != str(expected_value):
            raise PermissionError("OIDC assertion does not belong to this repository, ref, workflow, run and attempt")
    return claims


def _verify_active_agent_job(agent: str, claims: dict) -> dict:
    """Bind the OIDC token's current-job check_run_id to the matching active job."""
    claimed_check_run_id = str(claims.get("check_run_id", ""))
    if not claimed_check_run_id.isdigit():
        raise PermissionError("OIDC assertion is missing the current job check_run_id")
    url = f"https://api.github.com/repos/{REPOSITORY}/actions/runs/{RUN_ID}/jobs?per_page=100"
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": "Bearer " + GITHUB_TOKEN,
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "MatrixFlow-Agent-Coordinator",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as response:
            payload = json.loads(response.read())
    except Exception as exc:
        raise PermissionError("could not verify the active GitHub Actions agent job") from exc
    prefix = f"agents ({agent},"
    matches = [
        job for job in payload.get("jobs", [])
        if str(job.get("name", "")).startswith(prefix)
        and job.get("status") == "in_progress"
        and str(job.get("id", "")) == claimed_check_run_id
    ]
    if len(matches) != 1:
        raise PermissionError("OIDC current-job identity does not match the active GitHub matrix job")
    return {"job_id": matches[0].get("id"), "job_name": matches[0].get("name")}


def _request_mac(secret: bytes, method: str, path: str, timestamp: str, nonce: str, body: bytes) -> str:
    digest = hashlib.sha256(body).hexdigest()
    message = "\n".join((method.upper(), path, timestamp, nonce, digest)).encode("utf-8")
    return hmac.new(secret, message, hashlib.sha256).hexdigest()


class CoordinatorState:
    """Thread-safe state machine for one immutable collaboration generation."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.created_at = time.time()
        self.epoch = secrets.token_hex(16)
        self.deadline = self.created_at + RUN_TIMEOUT
        self.startup_deadline = self.created_at + STARTUP_TIMEOUT
        self.mission = "RUNNING"
        self.abort_reason = ""
        self.agents: dict[str, dict] = {}
        self.sessions: dict[str, bytes] = {}
        self.used_nonces: dict[str, dict[str, float]] = {}
        self.messages: list[dict] = []
        self.events: list[dict] = []

    def event(self, kind: str, agent: str = "", detail: str = "") -> None:
        self.events.append({"time": time.time(), "event": kind, "agent": agent, "detail": detail[:500]})
        self.events = self.events[-500:]

    def abort(self, reason: str, source: str = "") -> None:
        with self.lock:
            if self.mission != "RUNNING":
                return
            self.mission = "ABORTED"
            self.abort_reason = reason[:1000]
            now = time.time()
            self.event("generation_aborted", source, self.abort_reason)
            for record in self.agents.values():
                if record["state"] not in ("COMPLETED", "FAILED", "EXPIRED"):
                    record["state"] = "STOPPED"
                    record["detail"] = "generation fenced: " + self.abort_reason[:300]
                    record["state_since"] = now

    def register(self, agent: str, claims: dict, job: dict) -> str:
        if agent not in EXPECTED:
            raise ValueError("agent is not in the required run roster")
        with self.lock:
            if self.mission != "RUNNING":
                raise RuntimeError("this collaboration generation is already fenced")
            if agent in self.agents:
                raise RuntimeError("agent identity already registered for this generation")
            now = time.time()
            session_text = secrets.token_urlsafe(32)
            self.sessions[agent] = session_text.encode("utf-8")
            self.used_nonces[agent] = {}
            self.agents[agent] = {
                "agent": agent,
                "state": "STARTING",
                "detail": "OIDC identity admitted",
                "waiting_for": [],
                "registered_at": now,
                "last_heartbeat": now,
                "state_since": now,
                "heartbeat_count": 0,
                "failure": "",
                "job_id": job.get("job_id"),
                "job_name": job.get("job_name"),
                "check_run_id": claims.get("check_run_id"),
            }
            self.event("agent_registered", agent, str(job.get("job_name", "")))
            return session_text

    def verify_request(self, agent: str, method: str, path: str, headers, body: bytes) -> bool:
        try:
            timestamp = headers.get("X-MF-Timestamp", "")
            nonce = headers.get("X-MF-Nonce", "")
            signature = headers.get("X-MF-Signature", "")
            if not agent or len(nonce) < 16 or len(nonce) > 100 or not signature:
                return False
            sent_at = float(timestamp)
        except (TypeError, ValueError):
            return False
        now = time.time()
        if abs(now - sent_at) > 30:
            return False
        with self.lock:
            secret = self.sessions.get(agent)
            record = self.agents.get(agent)
            if secret is None or record is None:
                return False
            expected = _request_mac(secret, method, path, timestamp, nonce, body)
            if not hmac.compare_digest(expected, signature):
                return False
            used = self.used_nonces.setdefault(agent, {})
            for old_nonce, seen_at in list(used.items()):
                if now - seen_at > 90:
                    del used[old_nonce]
            if nonce in used:
                return False
            used[nonce] = now
            if self.mission == "RUNNING":
                record["last_heartbeat"] = now
            return True

    def heartbeat(self, agent: str) -> dict:
        with self.lock:
            record = self.agents[agent]
            if self.mission != "RUNNING":
                return {"accepted": False, "state": record["state"], "mission": self.mission, "epoch": self.epoch}
            record["last_heartbeat"] = time.time()
            record["heartbeat_count"] += 1
            return {"accepted": True, "state": record["state"], "mission": self.mission, "epoch": self.epoch}

    def set_state(self, agent: str, target: str, detail: str = "", waiting_for=None) -> dict:
        target = target.upper()
        allowed = {
            "STARTING": {"STARTING", "WORKING", "WAITING", "FAILED"},
            "WORKING": {"WORKING", "WAITING", "PROCESSING", "COMPLETED", "FAILED"},
            "WAITING": {"WAITING", "WORKING", "PROCESSING", "FAILED"},
            "PROCESSING": {"PROCESSING", "WORKING", "WAITING", "COMPLETED", "FAILED"},
            "COMPLETED": {"COMPLETED"},
            "FAILED": {"FAILED"},
        }
        if target not in allowed:
            raise ValueError("unknown agent state")
        with self.lock:
            if self.mission != "RUNNING":
                raise RuntimeError("generation is fenced; stop this agent")
            record = self.agents[agent]
            current = record["state"]
            if target not in allowed.get(current, set()):
                raise RuntimeError(f"invalid agent state transition: {current} -> {target}")
            now = time.time()
            if target != current:
                record["state_since"] = now
            record["state"] = target
            record["detail"] = str(detail)[:500]
            record["waiting_for"] = list(waiting_for or [])[:12] if target == "WAITING" else []
            record["last_heartbeat"] = now
            if target == "FAILED":
                record["failure"] = str(detail or "agent reported failure")[:1000]
                self.event("agent_failed", agent, record["failure"])
                self.abort(f"required agent {agent} failed: {record['failure']}", agent)
            elif target == "COMPLETED":
                record["completed_at"] = now
                self.event("agent_completed", agent, record["detail"])
                if all(self.agents.get(required, {}).get("state") == "COMPLETED" for required in EXPECTED):
                    self.mission = "COMPLETED"
                    self.event("generation_completed", agent, "all required agents completed")
            else:
                self.event("agent_state", agent, f"{target}: {record['detail']}")
            return {"agent": agent, "state": record["state"], "mission": self.mission}

    def add_message(self, agent: str, text: str) -> dict:
        row = {"agent": agent, "text": str(text)[:12000], "time": time.time()}
        with self.lock:
            if self.mission != "RUNNING":
                raise RuntimeError("generation is fenced; message rejected")
            self.messages.append(row)
            self.messages = self.messages[-500:]
            self.agents[agent]["last_heartbeat"] = row["time"]
            self.event("message", agent, row["text"][:300])
        return row

    def status(self) -> dict:
        now = time.time()
        with self.lock:
            agents = {}
            failed = {}
            completed = []
            for agent, record in self.agents.items():
                view = {
                    "state": record["state"],
                    "detail": record["detail"],
                    "waiting_for": record["waiting_for"],
                    "state_age_seconds": max(0, int(now - record["state_since"])),
                    "heartbeat_age_seconds": max(0, int(now - record["last_heartbeat"])),
                    "heartbeat_count": record["heartbeat_count"],
                    "job_id": record["job_id"],
                    "job_name": record["job_name"],
                    "failure": record["failure"],
                }
                agents[agent] = view
                if record["state"] == "COMPLETED":
                    completed.append(agent)
                if record["state"] in ("FAILED", "EXPIRED"):
                    failed[agent] = record["failure"] or record["detail"]
            missing = [agent for agent in EXPECTED if agent not in self.agents]
            return {
                "mission": self.mission,
                "epoch": self.epoch,
                "aborted": self.mission == "ABORTED",
                "abort_reason": self.abort_reason,
                "expected": list(EXPECTED),
                "registered": sorted(self.agents),
                "missing": missing,
                "completed": len(completed),
                "completed_agents": sorted(completed),
                "failed": failed,
                "agents": agents,
                "remaining_seconds": max(0, int(self.deadline - now)),
                "events": self.events[-100:],
            }

    def supervise_once(self, now=None) -> None:
        now = time.time() if now is None else now
        with self.lock:
            if self.mission != "RUNNING":
                return
            if now >= self.deadline:
                self.abort("overall collaboration deadline expired")
                return
            missing = [agent for agent in EXPECTED if agent not in self.agents]
            if missing and now >= self.startup_deadline:
                self.abort("required agents never registered before startup deadline: " + ",".join(missing))
                return
            for agent, record in list(self.agents.items()):
                state = record["state"]
                heartbeat_age = now - record["last_heartbeat"]
                state_age = now - record["state_since"]
                if state in ("COMPLETED", "FAILED", "EXPIRED", "STOPPED"):
                    continue
                if heartbeat_age > HEARTBEAT_TTL:
                    record["state"] = "EXPIRED"
                    record["failure"] = f"heartbeat lease expired after {int(heartbeat_age)} seconds"
                    self.event("agent_lease_expired", agent, record["failure"])
                    self.abort(f"agent {agent} lost its heartbeat lease: {record['failure']}", agent)
                    return
                limit = WAIT_TIMEOUT if state == "WAITING" else STATE_TIMEOUT
                if state_age > limit:
                    detail = f"{state.lower()} state made no progress for {int(state_age)} seconds"
                    record["failure"] = detail
                    record["state"] = "EXPIRED"
                    self.event("agent_state_timeout", agent, detail)
                    self.abort(f"agent {agent} timed out: {detail}", agent)
                    return


STATE = CoordinatorState()


def _authorized_admin(headers) -> bool:
    value = headers.get("Authorization", "")
    return value.startswith("Bearer ") and hmac.compare_digest(value[7:], ADMIN_TOKEN)


class Handler(BaseHTTPRequestHandler):
    server_version = "MatrixFlowCoordinator/2"

    def reply(self, status: int, obj: dict) -> None:
        data = json.dumps(obj, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0 or length > 2_000_000:
            raise ValueError("request body too large")
        return self.rfile.read(length) if length else b"{}"

    def authenticate(self, body: bytes) -> tuple[bool, str, bool]:
        if _authorized_admin(self.headers):
            return True, "admin", True
        agent = self.headers.get("X-MF-Agent", "")
        return STATE.verify_request(agent, self.command, self.path, self.headers, body), agent, False

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == "/health":
            return self.reply(200, {"ok": True, "service": "matrixflow-collaboration"})
        body = b""
        ok, agent, admin = self.authenticate(body)
        if not ok:
            return self.reply(401, {"error": "authentication required"})
        try:
            if path == "/status":
                return self.reply(200, STATE.status())
            if path == "/messages":
                with STATE.lock:
                    return self.reply(200, {"messages": STATE.messages[-200:]})
            if path.startswith("/files/"):
                if STATE.mission != "RUNNING":
                    return self.reply(409, {"error": "generation fenced", "status": STATE.status()})
                name = unquote(path[len("/files/"):])
                if not name or ".." in pathlib.PurePosixPath(name).parts or name.startswith("/"):
                    return self.reply(400, {"error": "bad path"})
                target = (ROOT / name).resolve()
                if ROOT not in target.parents:
                    return self.reply(400, {"error": "bad path"})
                if not target.is_file():
                    return self.reply(404, {"error": "not found", "path": name})
                return self.reply(200, {"path": name, "content": target.read_text(errors="replace")})
            return self.reply(404, {"error": "not found"})
        except Exception as exc:
            return self.reply(400, {"error": str(exc)[:500]})

    def do_POST(self) -> None:
        try:
            body_raw = self.read_body()
            body = json.loads(body_raw)
            if not isinstance(body, dict):
                return self.reply(400, {"error": "JSON object required"})
        except Exception:
            return self.reply(400, {"error": "invalid JSON or oversized body"})
        path = urlsplit(self.path).path

        if path == "/register":
            try:
                agent = str(body.get("agent", ""))
                if agent not in EXPECTED:
                    return self.reply(403, {"error": "agent is not in the run roster"})
                claims = _verify_oidc(str(body.get("oidc_token", "")))
                job = _verify_active_agent_job(agent, claims)
                session_text = STATE.register(agent, claims, job)
                return self.reply(200, {
                    "agent": agent,
                    "session_token": session_text,
                    "epoch": STATE.epoch,
                    "heartbeat_ttl_seconds": HEARTBEAT_TTL,
                    "state": "STARTING",
                })
            except PermissionError as exc:
                return self.reply(403, {"error": str(exc)})
            except RuntimeError as exc:
                return self.reply(409, {"error": str(exc)})
            except Exception as exc:
                return self.reply(400, {"error": str(exc)[:500]})

        ok, agent, admin = self.authenticate(body_raw)
        if not ok:
            return self.reply(401, {"error": "invalid or expired request authentication"})
        try:
            if path == "/heartbeat":
                if admin:
                    return self.reply(400, {"error": "agent identity required"})
                return self.reply(200, STATE.heartbeat(agent))
            if path == "/state":
                if admin:
                    return self.reply(400, {"error": "agent identity required"})
                result = STATE.set_state(agent, str(body.get("state", "")), str(body.get("detail", "")), body.get("waiting_for"))
                return self.reply(200, result)
            if path == "/messages":
                if admin:
                    return self.reply(400, {"error": "agent identity required"})
                row = STATE.add_message(agent, str(body.get("text", "")))
                return self.reply(200, {"accepted": True, "message": row})
            if path == "/files":
                if admin:
                    return self.reply(400, {"error": "agent identity required"})
                name = str(body.get("path", ""))
                if not name or ".." in pathlib.PurePosixPath(name).parts or name.startswith("/"):
                    return self.reply(400, {"error": "bad path"})
                target = (ROOT / name).resolve()
                if ROOT not in target.parents:
                    return self.reply(400, {"error": "bad path"})
                target.parent.mkdir(parents=True, exist_ok=True)
                payload = str(body.get("content", ""))
                temporary = target.with_suffix(target.suffix + ".tmp")
                temporary.write_text(payload, encoding="utf-8")
                os.replace(temporary, target)
                return self.reply(200, {"saved": True, "path": name, "bytes": target.stat().st_size})
            if path == "/complete":
                if admin:
                    return self.reply(400, {"error": "agent identity required"})
                result = STATE.set_state(agent, "COMPLETED", "agent deliverables uploaded and completion acknowledged")
                return self.reply(200, result)
            if path == "/fail":
                if admin:
                    return self.reply(400, {"error": "agent identity required"})
                result = STATE.set_state(agent, "FAILED", str(body.get("reason", "unspecified failure")))
                return self.reply(200, result)
            if path == "/abort":
                if not admin:
                    return self.reply(403, {"error": "admin authentication required"})
                STATE.abort(str(body.get("reason", "coordinator requested abort")), "coordinator")
                return self.reply(200, STATE.status())
            return self.reply(404, {"error": "not found"})
        except RuntimeError as exc:
            return self.reply(409, {"error": str(exc), "status": STATE.status()})
        except Exception as exc:
            return self.reply(400, {"error": str(exc)[:500]})

    def log_message(self, *_args) -> None:
        return


def main() -> None:
    server = ThreadingHTTPServer(("0.0.0.0", 8765), Handler)
    server.daemon_threads = True

    def supervisor() -> None:
        while True:
            time.sleep(2)
            STATE.supervise_once()

    threading.Thread(target=supervisor, daemon=True, name="matrixflow-supervisor").start()
    print(json.dumps({
        "event": "coordinator_started",
        "epoch": STATE.epoch,
        "expected_agents": list(EXPECTED),
        "heartbeat_ttl": HEARTBEAT_TTL,
        "startup_timeout": STARTUP_TIMEOUT,
        "waiting_timeout": WAIT_TIMEOUT,
        "state_timeout": STATE_TIMEOUT,
        "run_timeout": RUN_TIMEOUT,
    }), flush=True)
    server.serve_forever(poll_interval=0.5)


if __name__ == "__main__":
    main()
