#!/usr/bin/env python3
"""Bounded binary framing for the MatrixFlow User Relay Controller.

MFC1 is deliberately separate from the existing MFR1 compute-task frame.
Both use a short magic, a network-order header length, JSON metadata and
an unmodified binary payload with a SHA-256 integrity check.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import struct
from typing import Any

MAGIC = b"MFC1"
HEADER_LENGTH_BYTES = 4
FIXED_HEADER_BYTES = len(MAGIC) + HEADER_LENGTH_BYTES
MAX_HEADER_BYTES = 4096
DEFAULT_MAX_PAYLOAD_BYTES = 256 * 1024


class FrameError(ValueError):
    """Raised when a MatrixFlow binary frame is malformed or invalid."""


def encode_frame(metadata: dict[str, Any], payload: bytes,
                 max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES) -> bytes:
    if not isinstance(metadata, dict):
        raise FrameError("metadata must be an object")
    if not isinstance(payload, bytes):
        raise FrameError("payload must be bytes")
    if len(payload) > max_payload_bytes:
        raise FrameError("payload exceeds configured limit")

    header = dict(metadata)
    header["protocol"] = "MFC1"
    header["payload_bytes"] = len(payload)
    header["sha256"] = hashlib.sha256(payload).hexdigest()
    try:
        encoded_header = json.dumps(
            header, separators=(",", ":"), sort_keys=True
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise FrameError(f"metadata is not JSON serializable: {exc}") from exc

    if len(encoded_header) > MAX_HEADER_BYTES:
        raise FrameError("metadata header exceeds configured limit")
    return (
        MAGIC
        + struct.pack("!I", len(encoded_header))
        + encoded_header
        + payload
    )


def decode_frame(frame: bytes,
                 max_payload_bytes: int = DEFAULT_MAX_PAYLOAD_BYTES
                 ) -> tuple[dict[str, Any], bytes]:
    if not isinstance(frame, bytes):
        raise FrameError("frame must be bytes")
    if len(frame) < FIXED_HEADER_BYTES:
        raise FrameError("frame is shorter than its fixed header")
    if frame[:len(MAGIC)] != MAGIC:
        raise FrameError("invalid frame magic")

    header_size = struct.unpack("!I", frame[len(MAGIC):FIXED_HEADER_BYTES])[0]
    if header_size < 2 or header_size > MAX_HEADER_BYTES:
        raise FrameError("invalid metadata header length")
    if len(frame) < FIXED_HEADER_BYTES + header_size:
        raise FrameError("truncated metadata header")

    header_start = FIXED_HEADER_BYTES
    header_end = header_start + header_size
    try:
        metadata = json.loads(frame[header_start:header_end].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise FrameError("metadata is not valid UTF-8 JSON") from exc
    if not isinstance(metadata, dict):
        raise FrameError("metadata must decode to an object")
    if metadata.get("protocol") != "MFC1":
        raise FrameError("unsupported frame protocol")

    payload = frame[header_end:]
    if len(payload) > max_payload_bytes:
        raise FrameError("payload exceeds configured limit")
    if metadata.get("payload_bytes") != len(payload):
        raise FrameError("payload length does not match metadata")

    expected_hash = metadata.get("sha256")
    actual_hash = hashlib.sha256(payload).hexdigest()
    if not isinstance(expected_hash, str) or not hmac.compare_digest(
        expected_hash, actual_hash
    ):
        raise FrameError("payload checksum mismatch")
    return metadata, payload
