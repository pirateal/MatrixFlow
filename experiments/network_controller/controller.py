#!/usr/bin/env python3
"""Small NAT-safe MatrixFlow message controller.

Clients initiate outbound HTTPS requests to this loopback-only service.
The controller queues bounded binary messages by recipient identity and
delivers them with at-least-once semantics until the recipient acknowledges.
It is a relay, not a remote shell, arbitrary proxy, or direct peer socket.
"""
from __future__ import annotations

import argparse
import collections
import hmac
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from auth import GitHubOIDCVerifier
from durable_task_queue import (
    DurableTaskQueue,
    TaskConflictError,
    TaskLeaseError,
)
from protocol import (
    DEFAULT_MAX_PAYLOAD_BYTES,
    FrameError,
    decode_frame,
    encode_frame,
)

USER_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
MESSAGE_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}$")
MAX_JSON_BYTES = 16 * 1024
MAX_POLL_WAIT_SECONDS = 20
DEFAULT_QUEUE_DEPTH = 32
DEFAULT_PRESENCE_TTL_SECONDS = 60
DEFAULT_TASK_PAYLOAD_BYTES = 4 * 1024 * 1024
MAX_CONFIGURED_TASK_PAYLOAD_BYTES = 16 * 1024 * 1024


class ControllerState:
    """Thread-safe user registry, authorization table and bounded mailboxes."""

    def __init__(
        self,
        users: dict[str, dict[str, Any]],
        *,
        max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES,
        max_queue_depth: int = DEFAULT_QUEUE_DEPTH,
        presence_ttl_seconds: int = DEFAULT_PRESENCE_TTL_SECONDS,
        oidc_verifier: GitHubOIDCVerifier | None = None,
        task_queue: DurableTaskQueue | None = None,
        task_workers: set[str] | None = None,
    ) -> None:
        if not 1 <= max_payload_bytes <= DEFAULT_MAX_PAYLOAD_BYTES:
            raise ValueError("max_payload_bytes must be between 1 and 262144")
        if max_queue_depth < 1:
            raise ValueError("max_queue_depth must be positive")
        if presence_ttl_seconds < 5:
            raise ValueError("presence_ttl_seconds must be at least 5")
        if not isinstance(users, dict) or not users:
            raise ValueError("users must be a non-empty object")

        self.max_payload_bytes = max_payload_bytes
        self.max_queue_depth = max_queue_depth
        self.presence_ttl_seconds = presence_ttl_seconds
        self.oidc_verifier = oidc_verifier
        self.task_queue = task_queue
        self.task_workers = set(task_workers or ())
        self.task_max_payload_bytes = (
            task_queue.max_payload_bytes if task_queue is not None else 0
        )
        self.lock = threading.RLock()
        self.condition = threading.Condition(self.lock)
        self.users: dict[str, dict[str, Any]] = {}
        self.token_to_user: dict[str, str] = {}
        self.accepted_ids: set[tuple[str, str]] = set()
        self.acknowledged_ids: set[tuple[str, str]] = set()
        self.total_queued = 0
        self.total_delivered = 0
        self.total_acknowledged = 0

        for user_id, config in users.items():
            if not isinstance(user_id, str) or not USER_ID_PATTERN.fullmatch(user_id):
                raise ValueError(f"invalid user ID: {user_id!r}")
            if not isinstance(config, dict):
                raise ValueError(f"user config for {user_id} must be an object")
            token = config.get("token")
            audience = config.get("audience")
            if token is None and audience is None:
                raise ValueError(f"user {user_id} requires a local token or OIDC audience")
            if token is not None and (not isinstance(token, str) or len(token) < 24):
                raise ValueError(f"user {user_id} token must contain at least 24 characters")
            if audience is not None and (
                not isinstance(audience, str) or not audience.startswith("mfc-user-")
            ):
                raise ValueError(f"user {user_id} has an invalid OIDC audience")
            if token is not None and token in self.token_to_user:
                raise ValueError("each local user token must be unique")
            if audience is not None and oidc_verifier is None:
                raise ValueError(f"user {user_id} uses OIDC but no verifier is configured")
            is_admin = config.get("admin", False)
            if not isinstance(is_admin, bool):
                raise ValueError(f"user {user_id} admin flag must be boolean")
            allowed = config.get("allow", [])
            if not isinstance(allowed, list) or any(
                not isinstance(peer, str) or not USER_ID_PATTERN.fullmatch(peer)
                for peer in allowed
            ):
                raise ValueError(f"user {user_id} has an invalid allow list")
            if token is not None:
                self.token_to_user[token] = user_id
            self.users[user_id] = {
                "token": token,
                "audience": audience,
                "allowed": set(allowed),
                "admin": is_admin,
                "last_seen": 0.0,
                "agent_name": "",
                "queue": collections.deque(),
                "inflight": None,
                "next_sequence": 1,
            }

        for user_id, entry in self.users.items():
            unknown = entry["allowed"] - self.users.keys()
            if unknown:
                raise ValueError(f"user {user_id} allows unknown users: {sorted(unknown)}")
        unknown_workers = self.task_workers - self.users.keys()
        if unknown_workers:
            raise ValueError(f"unknown compute workers: {sorted(unknown_workers)}")
        if self.task_queue is None and self.task_workers:
            raise ValueError("compute workers cannot be configured while the task queue is disabled")

    def authenticate(self, authorization: str | None) -> str | None:
        if not isinstance(authorization, str) or not authorization.startswith("Bearer "):
            return None
        token = authorization[7:]
        if not token or len(token) > 4096:
            return None
        # Compare against every configured token to avoid a token-dependent early exit.
        match = None
        for candidate, user_id in self.token_to_user.items():
            if hmac.compare_digest(token, candidate):
                match = user_id
        if self.oidc_verifier is not None:
            for user_id, user in self.users.items():
                audience = user.get("audience")
                if audience and self.oidc_verifier.validate(token, audience):
                    match = user_id
        return match

    def connect(self, user_id: str, agent_name: str = "") -> dict[str, Any]:
        with self.condition:
            user = self.users[user_id]
            user["last_seen"] = time.monotonic()
            user["agent_name"] = agent_name[:80] if isinstance(agent_name, str) else ""
            return {
                "ok": True,
                "protocol": "MFC1",
                "user_id": user_id,
                "max_payload_bytes": self.max_payload_bytes,
                "heartbeat_seconds": 20,
            }

    def send(self, sender: str, metadata: dict[str, Any], payload: bytes
             ) -> tuple[int, dict[str, Any]]:
        message_id = metadata.get("message_id")
        recipient = metadata.get("to")
        claimed_sender = metadata.get("from")
        if not isinstance(message_id, str) or not MESSAGE_ID_PATTERN.fullmatch(message_id):
            return 400, {"ok": False, "error": "invalid_message_id"}
        if not isinstance(recipient, str) or not USER_ID_PATTERN.fullmatch(recipient):
            return 400, {"ok": False, "error": "invalid_recipient"}
        if claimed_sender != sender:
            return 403, {"ok": False, "error": "sender_identity_mismatch"}
        if recipient not in self.users:
            return 404, {"ok": False, "error": "recipient_not_found"}

        key = (sender, message_id)
        with self.condition:
            source = self.users[sender]
            target = self.users[recipient]
            if recipient not in source["allowed"]:
                return 403, {"ok": False, "error": "recipient_not_allowed"}
            if key in self.accepted_ids:
                return 200, {
                    "ok": True,
                    "duplicate": True,
                    "message_id": message_id,
                }
            queued_count = len(target["queue"]) + (1 if target["inflight"] else 0)
            if queued_count >= self.max_queue_depth:
                return 429, {"ok": False, "error": "recipient_queue_full"}

            sequence = target["next_sequence"]
            target["next_sequence"] += 1
            outgoing = {
                "version": 1,
                "message_id": message_id,
                "from": sender,
                "to": recipient,
                "sequence": sequence,
                "content_type": metadata.get("content_type", "application/octet-stream"),
            }
            frame = encode_frame(outgoing, payload, self.max_payload_bytes)
            target["queue"].append({
                "message_id": message_id,
                "frame": frame,
                "queued_at": time.monotonic(),
            })
            self.accepted_ids.add(key)
            self.total_queued += 1
            self.condition.notify_all()
            return 202, {
                "ok": True,
                "queued": True,
                "message_id": message_id,
                "recipient": recipient,
                "sequence": sequence,
            }

    def poll(self, user_id: str, wait_seconds: float) -> bytes | None:
        wait_seconds = min(max(float(wait_seconds), 0.0), MAX_POLL_WAIT_SECONDS)
        deadline = time.monotonic() + wait_seconds
        with self.condition:
            user = self.users[user_id]
            while True:
                user["last_seen"] = time.monotonic()
                if user["inflight"] is not None:
                    self.total_delivered += 1
                    return user["inflight"]["frame"]
                if user["queue"]:
                    user["inflight"] = user["queue"].popleft()
                    self.total_delivered += 1
                    return user["inflight"]["frame"]
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self.condition.wait(timeout=remaining)

    def acknowledge(self, user_id: str, message_id: str) -> tuple[int, dict[str, Any]]:
        with self.condition:
            user = self.users[user_id]
            inflight = user["inflight"]
            ack_key = (user_id, message_id)
            if inflight is None:
                if ack_key in self.acknowledged_ids:
                    return 200, {"ok": True, "acknowledged": message_id, "duplicate": True}
                return 404, {"ok": False, "error": "no_inflight_message"}
            if inflight["message_id"] != message_id:
                return 409, {"ok": False, "error": "message_id_mismatch"}
            user["inflight"] = None
            self.acknowledged_ids.add(ack_key)
            self.total_acknowledged += 1
            self.condition.notify_all()
            return 200, {"ok": True, "acknowledged": message_id}

    def status(self, user_id: str) -> dict[str, Any]:
        with self.lock:
            user = self.users[user_id]
            now = time.monotonic()
            return {
                "ok": True,
                "protocol": "MFC1",
                "user_id": user_id,
                "online": now - user["last_seen"] <= self.presence_ttl_seconds,
                "queued_messages": len(user["queue"]),
                "inflight_message": (
                    user["inflight"]["message_id"] if user["inflight"] else None
                ),
                "max_payload_bytes": self.max_payload_bytes,
            }

    def cluster_report(self) -> dict[str, Any]:
        """Aggregate relay counters; exposed only to a configured admin identity."""
        with self.lock:
            now = time.monotonic()
            users = {}
            for user_id, user in sorted(self.users.items()):
                users[user_id] = {
                    "online": now - user["last_seen"] <= self.presence_ttl_seconds,
                    "queued_messages": len(user["queue"]),
                    "inflight_message": (
                        user["inflight"]["message_id"] if user["inflight"] else None
                    ),
                }
            return {
                "ok": True,
                "protocol": "MFC1",
                "user_count": len(self.users),
                "online_users": sum(1 for value in users.values() if value["online"]),
                "total_queued": self.total_queued,
                "total_delivered": self.total_delivered,
                "total_acknowledged": self.total_acknowledged,
                "users": users,
            }

    def is_admin(self, user_id: str) -> bool:
        with self.lock:
            return bool(self.users[user_id]["admin"])


    def submit_task(
        self, submitter: str, metadata: dict[str, Any], payload: bytes
    ) -> tuple[int, dict[str, Any]]:
        """Submit a durable task. Only controller admin identities may enqueue work."""
        if self.task_queue is None:
            return 503, {"ok": False, "error": "compute_queue_disabled"}
        if not self.is_admin(submitter):
            return 403, {"ok": False, "error": "compute_submitter_required"}
        if not isinstance(metadata, dict):
            return 400, {"ok": False, "error": "task_metadata_object_required"}
        task_id = metadata.get("task_id")
        queue_name = metadata.get("queue_name", "default")
        task_type = metadata.get("task_type", "matrixflow.compute")
        max_attempts = metadata.get("max_attempts", 3)
        try:
            result = self.task_queue.enqueue(
                task_id,
                payload,
                queue_name=queue_name,
                task_type=task_type,
                max_attempts=max_attempts,
            )
        except TaskConflictError as exc:
            return 409, {"ok": False, "error": "task_id_conflict", "detail": str(exc)}
        except (TypeError, ValueError) as exc:
            return 400, {"ok": False, "error": "invalid_task", "detail": str(exc)}
        return (202 if result["created"] else 200), {
            "ok": True,
            "queued": True,
            **result,
        }

    def claim_task(
        self, worker_id: str, queue_name: str, lease_seconds: float
    ) -> tuple[int, dict[str, Any] | None]:
        """Claim work using the authenticated worker identity, never a client-supplied ID."""
        if self.task_queue is None:
            return 503, None
        if worker_id not in self.task_workers:
            return 403, None
        try:
            task = self.task_queue.claim(
                worker_id, queue_name=queue_name, lease_seconds=lease_seconds
            )
        except (TypeError, ValueError) as exc:
            return 400, {"error": str(exc)}
        return 200, task

    def heartbeat_task(
        self, worker_id: str, body: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        if self.task_queue is None:
            return 503, {"ok": False, "error": "compute_queue_disabled"}
        if worker_id not in self.task_workers:
            return 403, {"ok": False, "error": "compute_worker_required"}
        try:
            expires = self.task_queue.heartbeat(
                body.get("task_id"),
                worker_id,
                body.get("lease_token"),
                lease_seconds=body.get("lease_seconds", 60),
            )
        except TaskLeaseError as exc:
            return 409, {"ok": False, "error": "task_lease_lost", "detail": str(exc)}
        except (TypeError, ValueError) as exc:
            return 400, {"ok": False, "error": "invalid_heartbeat", "detail": str(exc)}
        return 200, {"ok": True, "lease_expires_at": expires}

    def complete_task(
        self, worker_id: str, metadata: dict[str, Any], result_payload: bytes
    ) -> tuple[int, dict[str, Any]]:
        if self.task_queue is None:
            return 503, {"ok": False, "error": "compute_queue_disabled"}
        if worker_id not in self.task_workers:
            return 403, {"ok": False, "error": "compute_worker_required"}
        try:
            result = self.task_queue.complete(
                metadata.get("task_id"),
                worker_id,
                metadata.get("lease_token"),
                result_payload,
            )
        except KeyError:
            return 404, {"ok": False, "error": "task_not_found"}
        except TaskLeaseError as exc:
            return 409, {"ok": False, "error": "task_lease_lost", "detail": str(exc)}
        except TaskConflictError as exc:
            return 409, {"ok": False, "error": "task_result_conflict", "detail": str(exc)}
        except (TypeError, ValueError, AttributeError) as exc:
            return 400, {"ok": False, "error": "invalid_task_result", "detail": str(exc)}
        return 200, {"ok": True, **result}

    def fail_task(
        self, worker_id: str, body: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        if self.task_queue is None:
            return 503, {"ok": False, "error": "compute_queue_disabled"}
        if worker_id not in self.task_workers:
            return 403, {"ok": False, "error": "compute_worker_required"}
        try:
            state = self.task_queue.fail(
                body.get("task_id"),
                worker_id,
                body.get("lease_token"),
                body.get("error"),
                retry_delay_seconds=body.get("retry_delay_seconds", 0),
            )
        except KeyError:
            return 404, {"ok": False, "error": "task_not_found"}
        except TaskLeaseError as exc:
            return 409, {"ok": False, "error": "task_lease_lost", "detail": str(exc)}
        except (TypeError, ValueError, AttributeError) as exc:
            return 400, {"ok": False, "error": "invalid_task_failure", "detail": str(exc)}
        return 200, {"ok": True, "status": state}

    def get_task(self, requester: str, task_id: str) -> tuple[int, dict[str, Any]]:
        if self.task_queue is None:
            return 503, {"ok": False, "error": "compute_queue_disabled"}
        if not self.is_admin(requester):
            return 403, {"ok": False, "error": "compute_admin_required"}
        try:
            task = self.task_queue.get(task_id)
        except (TypeError, ValueError) as exc:
            return 400, {"ok": False, "error": "invalid_task_id", "detail": str(exc)}
        if task is None:
            return 404, {"ok": False, "error": "task_not_found"}
        # Never expose payload bytes or lease fencing tokens in status JSON.
        for field in ("payload", "result", "lease_token"):
            task.pop(field, None)
        return 200, {"ok": True, "task": task}

    def get_task_result(
        self, requester: str, task_id: str
    ) -> tuple[int, dict[str, Any] | None]:
        if self.task_queue is None:
            return 503, None
        if not self.is_admin(requester):
            return 403, None
        try:
            task = self.task_queue.get(task_id)
        except (TypeError, ValueError):
            return 400, None
        if task is None:
            return 404, None
        if task["status"] != "succeeded" or task["result"] is None:
            return 409, None
        return 200, task

    def task_stats(self, requester: str) -> tuple[int, dict[str, Any]]:
        if self.task_queue is None:
            return 503, {"ok": False, "error": "compute_queue_disabled"}
        if not self.is_admin(requester):
            return 403, {"ok": False, "error": "compute_admin_required"}
        return 200, {"ok": True, **self.task_queue.stats()}

    def set_compute_gate(
        self, requester: str, gate_name: str, body: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        if self.task_queue is None:
            return 503, {"ok": False, "error": "compute_queue_disabled"}
        if not self.is_admin(requester):
            return 403, {"ok": False, "error": "compute_admin_required"}
        state = body.get("state") if isinstance(body, dict) else None
        if state not in {"pending", "released", "aborted", "done"}:
            return 400, {"ok": False, "error": "invalid_gate_state"}
        try:
            value = self.task_queue.set_gate(gate_name, state)
        except (TypeError, ValueError) as exc:
            return 400, {"ok": False, "error": "invalid_gate", "detail": str(exc)}
        return 200, {"ok": True, **value}

    def get_compute_gate(
        self, requester: str, gate_name: str
    ) -> tuple[int, dict[str, Any]]:
        if self.task_queue is None:
            return 503, {"ok": False, "error": "compute_queue_disabled"}
        if not self.is_admin(requester) and requester not in self.task_workers:
            return 403, {"ok": False, "error": "compute_identity_required"}
        try:
            return 200, {"ok": True, **self.task_queue.get_gate(gate_name)}
        except (TypeError, ValueError) as exc:
            return 400, {"ok": False, "error": "invalid_gate", "detail": str(exc)}

    def acknowledge_compute_gate(
        self, worker_id: str, gate_name: str, body: dict[str, Any]
    ) -> tuple[int, dict[str, Any]]:
        if self.task_queue is None:
            return 503, {"ok": False, "error": "compute_queue_disabled"}
        if worker_id not in self.task_workers:
            return 403, {"ok": False, "error": "compute_worker_required"}
        value = body.get("value") if isinstance(body, dict) else None
        if not isinstance(value, str):
            return 400, {"ok": False, "error": "gate_ack_value_required"}
        try:
            ack = self.task_queue.acknowledge_gate(gate_name, worker_id, value)
        except (TypeError, ValueError) as exc:
            return 400, {"ok": False, "error": "invalid_gate_ack", "detail": str(exc)}
        return 200, {"ok": True, **ack}


def make_handler(state: ControllerState):
    class Handler(BaseHTTPRequestHandler):
        # All responses set an explicit Content-Length, so HTTP/1.1 keep-alive
        # can safely reuse the outbound agent's TLS connection across requests.
        protocol_version = "HTTP/1.1"
        server_version = "MatrixFlowController/0.1"
        sys_version = ""

        def log_message(self, _format: str, *_args) -> None:
            # Never log authorization headers, message content or request paths.
            return

        def _send_json(self, status: int, value: dict[str, Any]) -> None:
            raw = json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_binary(self, status: int, raw: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", "application/vnd.matrixflow.frame")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _authenticate(self) -> str | None:
            user_id = state.authenticate(self.headers.get("Authorization"))
            if user_id is None:
                self._send_json(401, {"ok": False, "error": "unauthorized"})
            return user_id

        def _read_body(self, limit: int) -> bytes | None:
            try:
                length = int(self.headers.get("Content-Length", "-1"))
            except ValueError:
                self._send_json(400, {"ok": False, "error": "invalid_content_length"})
                return None
            if length < 0:
                self._send_json(411, {"ok": False, "error": "content_length_required"})
                return None
            if length > limit:
                self._send_json(413, {"ok": False, "error": "request_too_large"})
                return None
            raw = self.rfile.read(length)
            if len(raw) != length:
                self._send_json(400, {"ok": False, "error": "truncated_request_body"})
                return None
            return raw

        def do_POST(self) -> None:
            user_id = self._authenticate()
            if user_id is None:
                return
            path = urlsplit(self.path).path
            if path == "/v1/connect":
                raw = self._read_body(MAX_JSON_BYTES)
                if raw is None:
                    return
                try:
                    payload = json.loads(raw.decode("utf-8") or "{}")
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                if not isinstance(payload, dict):
                    self._send_json(400, {"ok": False, "error": "json_object_required"})
                    return
                self._send_json(200, state.connect(user_id, payload.get("agent_name", "")))
                return

            if path == "/v1/send-binary":
                raw = self._read_body(state.max_payload_bytes + 8 + 4096)
                if raw is None:
                    return
                try:
                    metadata, payload = decode_frame(raw, state.max_payload_bytes)
                except FrameError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                status, result = state.send(user_id, metadata, payload)
                self._send_json(status, result)
                return

            if path == "/v1/ack":
                raw = self._read_body(MAX_JSON_BYTES)
                if raw is None:
                    return
                try:
                    body = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                if not isinstance(body, dict) or not isinstance(body.get("message_id"), str):
                    self._send_json(400, {"ok": False, "error": "message_id_required"})
                    return
                status, result = state.acknowledge(user_id, body["message_id"])
                self._send_json(status, result)
                return


            if path.startswith("/v1/compute/gates/"):
                suffix = path[len("/v1/compute/gates/"):]
                parts = suffix.split("/")
                gate_name = parts[0] if parts else ""
                if len(parts) == 2 and parts[1] == "ack":
                    raw = self._read_body(MAX_JSON_BYTES)
                    if raw is None:
                        return
                    try:
                        body = json.loads(raw.decode("utf-8") or "{}")
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        self._send_json(400, {"ok": False, "error": "invalid_json"})
                        return
                    if not isinstance(body, dict):
                        self._send_json(400, {"ok": False, "error": "json_object_required"})
                        return
                    status, result = state.acknowledge_compute_gate(user_id, gate_name, body)
                    self._send_json(status, result)
                    return
                if len(parts) == 1:
                    raw = self._read_body(MAX_JSON_BYTES)
                    if raw is None:
                        return
                    try:
                        body = json.loads(raw.decode("utf-8") or "{}")
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        self._send_json(400, {"ok": False, "error": "invalid_json"})
                        return
                    if not isinstance(body, dict):
                        self._send_json(400, {"ok": False, "error": "json_object_required"})
                        return
                    status, result = state.set_compute_gate(user_id, gate_name, body)
                    self._send_json(status, result)
                    return

            if path == "/v1/tasks":
                if state.task_queue is None:
                    self._send_json(503, {"ok": False, "error": "compute_queue_disabled"})
                    return
                raw = self._read_body(state.task_max_payload_bytes + 8 + 4096)
                if raw is None:
                    return
                try:
                    metadata, payload = decode_frame(raw, state.task_max_payload_bytes)
                except FrameError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                status, result = state.submit_task(user_id, metadata, payload)
                self._send_json(status, result)
                return

            if path == "/v1/tasks/claim":
                raw = self._read_body(MAX_JSON_BYTES)
                if raw is None:
                    return
                try:
                    body = json.loads(raw.decode("utf-8") or "{}")
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                if not isinstance(body, dict):
                    self._send_json(400, {"ok": False, "error": "json_object_required"})
                    return
                status, task = state.claim_task(
                    user_id,
                    body.get("queue_name", "default"),
                    body.get("lease_seconds", 60),
                )
                if status != 200:
                    error = {
                        400: "invalid_claim",
                        403: "compute_worker_required",
                        503: "compute_queue_disabled",
                    }.get(status, "claim_failed")
                    self._send_json(status, {"ok": False, "error": error})
                    return
                if task is None:
                    self.send_response(204)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                frame = encode_frame(
                    {
                        "task_id": task["task_id"],
                        "queue_name": task["queue_name"],
                        "task_type": task["task_type"],
                        "lease_token": task["lease_token"],
                        "lease_expires_at": task["lease_expires_at"],
                        "attempts": task["attempts"],
                        "max_attempts": task["max_attempts"],
                        "payload_sha256": task["payload_sha256"],
                    },
                    task["payload"],
                    state.task_max_payload_bytes,
                )
                self._send_binary(200, frame)
                return

            if path == "/v1/tasks/heartbeat":
                raw = self._read_body(MAX_JSON_BYTES)
                if raw is None:
                    return
                try:
                    body = json.loads(raw.decode("utf-8") or "{}")
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                if not isinstance(body, dict):
                    self._send_json(400, {"ok": False, "error": "json_object_required"})
                    return
                status, result = state.heartbeat_task(user_id, body)
                self._send_json(status, result)
                return

            if path == "/v1/tasks/complete":
                if state.task_queue is None:
                    self._send_json(503, {"ok": False, "error": "compute_queue_disabled"})
                    return
                raw = self._read_body(state.task_max_payload_bytes + 8 + 4096)
                if raw is None:
                    return
                try:
                    metadata, payload = decode_frame(raw, state.task_max_payload_bytes)
                except FrameError as exc:
                    self._send_json(400, {"ok": False, "error": str(exc)})
                    return
                status, result = state.complete_task(user_id, metadata, payload)
                self._send_json(status, result)
                return

            if path == "/v1/tasks/fail":
                raw = self._read_body(MAX_JSON_BYTES)
                if raw is None:
                    return
                try:
                    body = json.loads(raw.decode("utf-8") or "{}")
                except (UnicodeDecodeError, json.JSONDecodeError):
                    self._send_json(400, {"ok": False, "error": "invalid_json"})
                    return
                if not isinstance(body, dict):
                    self._send_json(400, {"ok": False, "error": "json_object_required"})
                    return
                status, result = state.fail_task(user_id, body)
                self._send_json(status, result)
                return

            self._send_json(404, {"ok": False, "error": "not_found"})

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            if parsed.path == "/health":
                self._send_json(200, {"ok": True, "service": "matrixflow-network-controller"})
                return
            user_id = self._authenticate()
            if user_id is None:
                return
            if parsed.path == "/v1/status":
                self._send_json(200, state.status(user_id))
                return

            if parsed.path.startswith("/v1/compute/gates/"):
                suffix = parsed.path[len("/v1/compute/gates/"):]
                parts = suffix.split("/")
                if len(parts) == 1:
                    status, result = state.get_compute_gate(user_id, parts[0])
                    self._send_json(status, result)
                    return

            if parsed.path == "/v1/tasks/stats":
                status, result = state.task_stats(user_id)
                self._send_json(status, result)
                return
            if parsed.path.startswith("/v1/tasks/result/"):
                task_id = parsed.path.rsplit("/", 1)[-1]
                status, task = state.get_task_result(user_id, task_id)
                if status != 200 or task is None:
                    self._send_json(status, {
                        "ok": False,
                        "error": {
                            400: "invalid_task_id",
                            403: "compute_admin_required",
                            404: "task_not_found",
                            409: "task_not_completed",
                            503: "compute_queue_disabled",
                        }.get(status, "task_result_unavailable"),
                    })
                    return
                frame = encode_frame(
                    {
                        "task_id": task_id,
                        "result_sha256": task["result_sha256"],
                        "completed_at": task["completed_at"],
                    },
                    task["result"],
                    state.task_max_payload_bytes,
                )
                self._send_binary(200, frame)
                return
            if parsed.path.startswith("/v1/tasks/"):
                task_id = parsed.path.rsplit("/", 1)[-1]
                status, result = state.get_task(user_id, task_id)
                self._send_json(status, result)
                return
            if parsed.path == "/v1/cluster-report":
                if not state.is_admin(user_id):
                    self._send_json(403, {"ok": False, "error": "admin_identity_required"})
                    return
                self._send_json(200, state.cluster_report())
                return
            if parsed.path == "/v1/poll-binary":
                query = parse_qs(parsed.query)
                try:
                    wait = float(query.get("wait", ["20"])[0])
                except ValueError:
                    self._send_json(400, {"ok": False, "error": "invalid_wait"})
                    return
                ack_ids = query.get("ack", [])
                if len(ack_ids) > 1:
                    self._send_json(400, {"ok": False, "error": "single_acknowledgement_only"})
                    return
                if ack_ids:
                    ack_status, ack_result = state.acknowledge(user_id, ack_ids[0])
                    if ack_status != 200:
                        self._send_json(ack_status, ack_result)
                        return
                frame = state.poll(user_id, wait)
                if frame is None:
                    self.send_response(204)
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                self._send_binary(200, frame)
                return
            self._send_json(404, {"ok": False, "error": "not_found"})

    return Handler


class NetworkControllerServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, state: ControllerState):
        self.state = state
        super().__init__(address, make_handler(state))


def load_config(path: str) -> tuple[dict[str, dict[str, Any]], dict[str, int], GitHubOIDCVerifier | None]:
    try:
        config = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read controller config: {exc}") from exc
    if not isinstance(config, dict) or not isinstance(config.get("users"), dict):
        raise ValueError("config must contain a users object")
    limits = config.get("limits", {})
    if not isinstance(limits, dict):
        raise ValueError("limits must be an object")
    oidc_config = config.get("oidc")
    verifier = None
    if oidc_config is not None:
        if not isinstance(oidc_config, dict):
            raise ValueError("oidc config must be an object")
        required = ("repository", "repository_id", "ref", "workflow_ref")
        if any(
            not isinstance(oidc_config.get(key), str) or not oidc_config[key]
            for key in required
        ):
            raise ValueError("oidc config is missing a required string claim")
        run_id = oidc_config.get("run_id")
        allow_any_run = oidc_config.get("allow_any_run", False)
        if not isinstance(allow_any_run, bool):
            raise ValueError("oidc.allow_any_run must be boolean")
        if run_id is None and not allow_any_run:
            raise ValueError(
                "oidc.run_id is required unless oidc.allow_any_run=true"
            )
        if run_id is not None and (
            not isinstance(run_id, str) or not run_id.isdigit()
        ):
            raise ValueError("oidc.run_id must be a numeric string")
        if run_id is not None and allow_any_run:
            raise ValueError(
                "set either oidc.run_id or oidc.allow_any_run=true, not both"
            )
        verifier = GitHubOIDCVerifier(
            oidc_config["repository"],
            oidc_config["repository_id"],
            oidc_config["ref"],
            oidc_config["workflow_ref"],
            run_id,
        )
    return config["users"], {
        "max_payload_bytes": int(limits.get("max_payload_bytes", DEFAULT_MAX_PAYLOAD_BYTES)),
        "max_queue_depth": int(limits.get("max_queue_depth", DEFAULT_QUEUE_DEPTH)),
        "presence_ttl_seconds": int(limits.get("presence_ttl_seconds", DEFAULT_PRESENCE_TTL_SECONDS)),
    }, verifier



def load_compute_config(
    path: str, users: dict[str, dict[str, Any]]
) -> tuple[DurableTaskQueue | None, set[str]]:
    """Load optional durable compute queue settings; disabled by default."""
    try:
        config = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read controller config: {exc}") from exc
    if not isinstance(config, dict):
        raise ValueError("controller config must be an object")
    compute = config.get("compute", {})
    if not isinstance(compute, dict):
        raise ValueError("compute config must be an object")
    enabled = compute.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ValueError("compute.enabled must be boolean")
    workers = compute.get("workers", [])
    if not isinstance(workers, list) or any(
        not isinstance(worker, str) or not USER_ID_PATTERN.fullmatch(worker)
        for worker in workers
    ):
        raise ValueError("compute.workers must be a list of configured user IDs")
    worker_set = set(workers)
    if len(worker_set) != len(workers):
        raise ValueError("compute.workers contains duplicate identities")
    unknown = worker_set - users.keys()
    if unknown:
        raise ValueError(f"compute.workers contains unknown users: {sorted(unknown)}")
    if not enabled:
        if worker_set:
            raise ValueError("compute.workers requires compute.enabled=true")
        return None, set()

    database_path = compute.get("database_path")
    if not isinstance(database_path, str) or not database_path.strip():
        raise ValueError("compute.database_path is required when compute is enabled")
    max_payload_bytes = int(
        compute.get("max_payload_bytes", DEFAULT_TASK_PAYLOAD_BYTES)
    )
    if not 1 <= max_payload_bytes <= MAX_CONFIGURED_TASK_PAYLOAD_BYTES:
        raise ValueError(
            "compute.max_payload_bytes must be between 1 and 16777216"
        )
    if not worker_set:
        raise ValueError("at least one compute worker identity is required")
    resolved_path = Path(database_path).expanduser()
    if not resolved_path.is_absolute():
        resolved_path = Path(path).expanduser().resolve().parent / resolved_path
    queue = DurableTaskQueue(
        resolved_path,
        max_payload_bytes=max_payload_bytes,
    )
    return queue, worker_set


def main() -> int:
    parser = argparse.ArgumentParser(description="MatrixFlow user-to-user binary relay controller")
    parser.add_argument("--config", required=True, help="local JSON user/ACL config; keep it private")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    if args.host not in ("127.0.0.1", "::1", "localhost"):
        parser.error("the prototype binds to loopback only; expose it through a TLS tunnel or TLS proxy")
    try:
        users, limits, verifier = load_config(args.config)
        task_queue, task_workers = load_compute_config(args.config, users)
        state = ControllerState(
            users,
            oidc_verifier=verifier,
            task_queue=task_queue,
            task_workers=task_workers,
            **limits,
        )
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    server = NetworkControllerServer((args.host, args.port), state)
    print(
        f"MFC_CONTROLLER_READY host={args.host} port={server.server_address[1]} "
        f"users={len(users)} protocol=MFC1 "
        f"compute={'enabled' if task_queue is not None else 'disabled'} "
        f"compute_workers={len(task_workers)}",
        flush=True,
    )
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
