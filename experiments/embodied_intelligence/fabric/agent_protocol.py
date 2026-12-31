"""Typed MatrixFlow Agent Fabric event envelope.

The transport is the existing authenticated MatrixFlow WebSocket relay. This
module defines the versioned application message contract shared by all roles.
"""
from __future__ import annotations

import json
import time
import uuid
from typing import Any

SCHEMA_VERSION = 1
ROLES = {"agent", "vision", "spatial", "reasoning", "planner"}
EVENT_TYPES = {
    "object_detections", "scene_state", "reasoning_request", "reasoning_result",
    "plan_request", "agent_proposal", "action_approval", "action_result",
    "operator_feedback", "feedback_result", "memory_query", "memory_result",
    "worker_heartbeat", "worker_status", "task_error",
}
MAX_EVENT_BYTES = 2 * 1024 * 1024


class ProtocolError(ValueError):
    pass


def make_event(
    event_type: str,
    source: str,
    destination: str,
    session_id: str,
    task_id: str,
    trace_id: str,
    sequence: int,
    payload: dict[str, Any],
    *,
    priority: int = 5,
    expires_after_ms: int = 15_000,
) -> dict[str, Any]:
    event = {
        "type": "mf_event",
        "schema_version": SCHEMA_VERSION,
        "event_id": str(uuid.uuid4()),
        "event_type": event_type,
        "source": source,
        "destination": destination,
        "session_id": str(session_id)[:100],
        "task_id": str(task_id)[:100],
        "trace_id": str(trace_id)[:100],
        "sequence": int(sequence),
        "created_at": time.time(),
        "expires_after_ms": max(100, min(int(expires_after_ms), 300_000)),
        "priority": max(0, min(int(priority), 9)),
        "payload": payload,
    }
    validate_event(event)
    return event


def validate_event(event: Any) -> dict[str, Any]:
    if not isinstance(event, dict) or event.get("type") != "mf_event":
        raise ProtocolError("event must be an mf_event object")
    if event.get("schema_version") != SCHEMA_VERSION:
        raise ProtocolError("unsupported event schema version")
    for key in ("event_id", "event_type", "source", "destination",
                "session_id", "task_id", "trace_id"):
        value = event.get(key)
        if not isinstance(value, str) or not value or len(value) > 160:
            raise ProtocolError(f"invalid {key}")
    if event["event_type"] not in EVENT_TYPES:
        raise ProtocolError("unsupported event_type")
    if event["source"] not in ROLES or event["destination"] not in ROLES:
        raise ProtocolError("unknown source or destination role")
    if not isinstance(event.get("payload"), dict):
        raise ProtocolError("payload must be an object")
    try:
        sequence = int(event.get("sequence"))
        expiry = int(event.get("expires_after_ms"))
        created = float(event.get("created_at"))
        priority = int(event.get("priority"))
    except (TypeError, ValueError):
        raise ProtocolError("invalid event metadata")
    if sequence < 0 or expiry < 100 or expiry > 300_000 or not 0 <= priority <= 9:
        raise ProtocolError("event metadata is out of range")
    if created + expiry / 1000.0 < time.time():
        raise ProtocolError("event expired")
    if len(json.dumps(event, separators=(",", ":"), ensure_ascii=False).encode("utf-8")) > MAX_EVENT_BYTES:
        raise ProtocolError("event too large")
    return event
