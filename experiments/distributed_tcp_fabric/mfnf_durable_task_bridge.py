"""Bridge MFNF tile envelopes to MatrixFlow's durable SQLite compute queue.

Transport-neutral integration: a coordinator enqueues a validated tile, a
worker claims and computes it, and the coordinator verifies identity and hash.
The existing MFC1 transport can carry these task payloads and result bytes.
"""
from __future__ import annotations

import hashlib
import json
import struct
from typing import Any

from mfnf_tile_envelope import TileEnvelope
from mfnf_two_worker_tile import matmul, unpack_i4

TASK_TYPE = "matrixflow.mfnf.int4_matmul.v1"
_RESULT_PREFIX = struct.Struct("!I")


class TileTaskError(ValueError):
    """Invalid tile task or result."""


def enqueue_tile(queue: Any, envelope: TileEnvelope, *, queue_name: str | None = None,
                 max_attempts: int = 3, now: float | None = None) -> dict[str, Any]:
    """Durably enqueue to the addressed worker queue; identical IDs are idempotent."""
    target_queue = envelope.destination_worker if queue_name is None else queue_name
    return queue.enqueue(
        envelope.task_id, envelope.encode(), queue_name=target_queue,
        task_type=TASK_TYPE, max_attempts=max_attempts, now=now,
    )


def _encode_result(envelope: TileEnvelope, values: list[int]) -> bytes:
    metadata = {
        "version": 1, "task_id": envelope.task_id,
        "session_id": envelope.session_id, "tensor_id": envelope.tensor_id,
        "tile_index": list(envelope.tile_index),
        "source_worker": envelope.source_worker,
        "destination_worker": envelope.destination_worker,
        "shape": [2, 2], "dtype": "int32",
        "input_sha256": hashlib.sha256(envelope.payload).hexdigest(),
        "value_count": len(values),
    }
    header = json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode()
    return _RESULT_PREFIX.pack(len(header)) + header + struct.pack("!4i", *values)


def decode_tile_result(data: bytes) -> tuple[dict[str, Any], list[int]]:
    if len(data) < _RESULT_PREFIX.size:
        raise TileTaskError("truncated result prefix")
    (size,) = _RESULT_PREFIX.unpack_from(data)
    end = _RESULT_PREFIX.size + size
    if size < 1 or end + 16 != len(data):
        raise TileTaskError("invalid result frame length")
    try:
        metadata = json.loads(data[_RESULT_PREFIX.size:end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise TileTaskError("invalid result metadata") from exc
    if not isinstance(metadata, dict) or metadata.get("version") != 1:
        raise TileTaskError("unsupported result schema")
    values = list(struct.unpack("!4i", data[end:]))
    if metadata.get("value_count") != 4 or metadata.get("shape") != [2, 2]:
        raise TileTaskError("unexpected result shape")
    return metadata, values


def execute_claimed_tile(queue: Any, lease: dict[str, Any], worker_id: str,
                         *, now: float | None = None) -> dict[str, Any]:
    """Compute an INT4 2x2 matmul and commit under the current lease token."""
    if lease.get("task_type") != TASK_TYPE:
        raise TileTaskError("unsupported durable task type")
    if lease.get("lease_owner") != worker_id:
        raise TileTaskError("lease owner does not match worker")
    envelope = TileEnvelope.decode(lease["payload"])
    if envelope.task_id != lease.get("task_id"):
        raise TileTaskError("envelope and durable task IDs differ")
    if envelope.destination_worker != worker_id:
        raise TileTaskError("tile is addressed to a different worker")
    if envelope.dtype != "int4" or envelope.shape != (2, 2, 2):
        raise TileTaskError("v1 bridge accepts only INT4 2x2 matrix products")
    if len(unpack_i4(envelope.payload, 8)) != 8:
        raise TileTaskError("INT4 tile must contain two 2x2 matrices")
    values = matmul(envelope.payload)
    result = _encode_result(envelope, values)
    completion = queue.complete(
        envelope.task_id, worker_id, lease["lease_token"], result, now=now
    )
    return {"task_id": envelope.task_id, "values": values,
            "result_sha256": completion["result_sha256"],
            "completed": completion["completed"]}


def verify_completed_tile(queue: Any, task_id: str,
                          expected: TileEnvelope) -> dict[str, Any]:
    """Verify the committed result hash, tile identity, and independent math."""
    state = queue.get(task_id)
    if state is None or state.get("status") != "succeeded":
        raise TileTaskError("tile task has no committed result")
    result = state.get("result")
    if not isinstance(result, bytes):
        raise TileTaskError("committed result bytes are missing")
    digest = hashlib.sha256(result).hexdigest()
    if digest != state.get("result_sha256"):
        raise TileTaskError("durable queue result digest mismatch")
    metadata, values = decode_tile_result(result)
    identity = {
        "task_id": expected.task_id, "session_id": expected.session_id,
        "tensor_id": expected.tensor_id, "tile_index": list(expected.tile_index),
        "source_worker": expected.source_worker,
        "destination_worker": expected.destination_worker,
        "input_sha256": hashlib.sha256(expected.payload).hexdigest(),
    }
    if any(metadata.get(key) != value for key, value in identity.items()):
        raise TileTaskError("result identity does not match submitted tile")
    if values != matmul(expected.payload):
        raise TileTaskError("worker result differs from independent reference")
    return {"task_id": task_id, "values": values, "result_sha256": digest,
            "completed_by": state.get("completed_by"), "verified": True}
