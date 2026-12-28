"""Durable MFNF tile messages for the persistent worker-session protocol.

The coordinator keeps the SQLite lease token locally. Only the task bytes cross
TLS; the worker returns result bytes, and the coordinator commits them using
its locally retained lease token. This keeps lease authority off the wire.
"""
from __future__ import annotations

import base64
import hashlib
from typing import Any

from mfnf_durable_task_bridge import (
    TASK_TYPE, TileTaskError, _encode_result, decode_tile_result,
)
from mfnf_tile_envelope import TileEnvelope
from mfnf_two_worker_tile import matmul, unpack_i4


class DurableSessionError(ValueError):
    """Invalid durable-task session message."""


def task_record_from_lease(lease: dict[str, Any], worker_id: str) -> dict[str, Any]:
    if lease.get("task_type") != TASK_TYPE:
        raise DurableSessionError("unsupported durable task type")
    if lease.get("lease_owner") != worker_id:
        raise DurableSessionError("lease owner does not match connected worker")
    payload = lease.get("payload")
    if not isinstance(payload, bytes):
        raise DurableSessionError("leased task payload must be bytes")
    envelope = TileEnvelope.decode(payload)
    if envelope.task_id != lease.get("task_id"):
        raise DurableSessionError("durable task and tile IDs differ")
    if envelope.destination_worker != worker_id:
        raise DurableSessionError("tile is addressed to a different worker")
    return {
        "kind": "task",
        "task_id": envelope.task_id,
        "tile": {
            "task_type": TASK_TYPE,
            "payload_b64": base64.b64encode(payload).decode("ascii"),
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
        },
    }


def compute_task_record(message: dict[str, Any], worker_id: str) -> dict[str, Any]:
    if message.get("kind") != "task" or not isinstance(message.get("tile"), dict):
        raise DurableSessionError("expected a task record")
    task_id = message.get("task_id")
    tile = message["tile"]
    if tile.get("task_type") != TASK_TYPE:
        raise DurableSessionError("unsupported task type")
    encoded = tile.get("payload_b64")
    if not isinstance(encoded, str):
        raise DurableSessionError("task payload is missing")
    try:
        payload = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise DurableSessionError("invalid base64 task payload") from exc
    if hashlib.sha256(payload).hexdigest() != tile.get("payload_sha256"):
        raise DurableSessionError("task payload digest mismatch")
    envelope = TileEnvelope.decode(payload)
    if envelope.task_id != task_id:
        raise DurableSessionError("task message and tile IDs differ")
    if envelope.destination_worker != worker_id:
        raise DurableSessionError("task is addressed to a different worker")
    if envelope.dtype != "int4" or envelope.shape != (2, 2, 2):
        raise DurableSessionError("v1 session supports INT4 2x2 matrix products only")
    if len(unpack_i4(envelope.payload, 8)) != 8:
        raise DurableSessionError("INT4 tile must contain two 2x2 matrices")
    result = _encode_result(envelope, matmul(envelope.payload))
    return {
        "kind": "result",
        "worker_id": worker_id,
        "task_id": task_id,
        "result_b64": base64.b64encode(result).decode("ascii"),
        "result_sha256": hashlib.sha256(result).hexdigest(),
    }


def commit_result_record(queue: Any, lease: dict[str, Any], worker_id: str,
                         message: dict[str, Any], *, now: float | None = None) -> dict[str, Any]:
    if message.get("kind") != "result":
        raise DurableSessionError("expected a result record")
    if message.get("worker_id") != worker_id or message.get("task_id") != lease.get("task_id"):
        raise DurableSessionError("result identity does not match active lease")
    encoded = message.get("result_b64")
    if not isinstance(encoded, str):
        raise DurableSessionError("result payload is missing")
    try:
        result = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise DurableSessionError("invalid base64 result payload") from exc
    digest = hashlib.sha256(result).hexdigest()
    if digest != message.get("result_sha256"):
        raise DurableSessionError("result digest mismatch")
    metadata, values = decode_tile_result(result)
    expected = TileEnvelope.decode(lease["payload"])
    if metadata.get("task_id") != expected.task_id:
        raise DurableSessionError("result tile identity mismatch")
    if metadata.get("input_sha256") != hashlib.sha256(expected.payload).hexdigest():
        raise DurableSessionError("result input digest mismatch")
    if values != matmul(expected.payload):
        raise DurableSessionError("worker result failed independent recomputation")
    completion = queue.complete(
        expected.task_id, worker_id, lease["lease_token"], result, now=now
    )
    return {
        "task_id": expected.task_id,
        "values": values,
        "result_sha256": completion["result_sha256"],
        "completed": completion["completed"],
    }


def execute_worker_session_message(session: Any, message: dict[str, Any]) -> dict[str, Any]:
    """Execute one task received by WorkerSession and send its result envelope."""
    worker_id = session.config.worker_id
    result = compute_task_record(message, worker_id)
    # WorkerSession.return_result wraps this as the protocol's result record.
    session.return_result(result["task_id"], {
        "worker_id": result["worker_id"],
        "result_b64": result["result_b64"],
        "result_sha256": result["result_sha256"],
    })
    return result


def commit_worker_session_result(queue: Any, lease: dict[str, Any],
                                  worker_id: str, message: dict[str, Any],
                                  *, now: float | None = None) -> dict[str, Any]:
    """Unwrap the existing WorkerSession result shape and commit its payload."""
    if message.get("kind") != "result":
        raise DurableSessionError("expected worker-session result record")
    if message.get("worker_id") != worker_id or message.get("task_id") != lease.get("task_id"):
        raise DurableSessionError("worker-session result identity mismatch")
    result = message.get("result")
    if not isinstance(result, dict):
        raise DurableSessionError("worker-session result body is missing")
    normalized = {"kind": "result", "worker_id": worker_id,
                  "task_id": lease["task_id"],
                  "result_b64": result.get("result_b64"),
                  "result_sha256": result.get("result_sha256")}
    return commit_result_record(queue, lease, worker_id, normalized, now=now)
