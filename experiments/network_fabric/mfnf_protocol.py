"""Bounded binary framing and run-scoped worker tickets for MFNF.

This module is transport-neutral: TLS must be supplied by the socket/stream
owner. HMAC authenticates frames and tickets; it does not replace TLS.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import struct
import time
from dataclasses import dataclass

MAGIC = b"MFNF"
VERSION = 1
HEADER = struct.Struct("!4sBBHII")
TAG_BYTES = hashlib.sha256().digest_size
MAX_PAYLOAD = 8 * 1024 * 1024
MAX_TICKET_BYTES = 2048

REGISTER, DATA, ACK, HEARTBEAT, ERROR = range(1, 6)


class ProtocolError(ValueError):
    """Invalid or unauthenticated MFNF record."""


@dataclass(frozen=True)
class Frame:
    kind: int
    sequence: int
    payload: bytes
    flags: int = 0


@dataclass
class SequenceGuard:
    """Per-session monotonic sequence check; instantiate after authentication.

    A guard is intentionally scoped to one worker session. It rejects duplicate
    and out-of-order records, but does not provide durable replay protection
    across reconnects; the coordinator must bind session IDs and ticket use.
    """
    highest: int = -1

    def accept(self, sequence: int) -> None:
        if type(sequence) is not int or not 0 <= sequence <= 0xFFFFFFFF:
            raise ProtocolError("sequence out of range")
        if sequence <= self.highest:
            raise ProtocolError("duplicate or out-of-order sequence")
        self.highest = sequence


def encode_frame(frame: Frame, key: bytes) -> bytes:
    if not isinstance(key, bytes) or len(key) < 32:
        raise ProtocolError("frame key must contain at least 32 bytes")
    if frame.kind not in (REGISTER, DATA, ACK, HEARTBEAT, ERROR):
        raise ProtocolError("unsupported frame kind")
    if not 0 <= frame.flags <= 0xFFFF:
        raise ProtocolError("flags out of range")
    if not 0 <= frame.sequence <= 0xFFFFFFFF:
        raise ProtocolError("sequence out of range")
    if not isinstance(frame.payload, bytes) or len(frame.payload) > MAX_PAYLOAD:
        raise ProtocolError("payload must be bytes within configured limit")
    header = HEADER.pack(MAGIC, VERSION, frame.kind, frame.flags,
                         frame.sequence, len(frame.payload))
    body = header + frame.payload
    return body + hmac.new(key, body, hashlib.sha256).digest()


def decode_frame(record: bytes, key: bytes) -> Frame:
    if not isinstance(key, bytes) or len(key) < 32:
        raise ProtocolError("frame key must contain at least 32 bytes")
    if len(record) < HEADER.size + TAG_BYTES:
        raise ProtocolError("truncated frame")
    magic, version, kind, flags, sequence, size = HEADER.unpack_from(record)
    if magic != MAGIC or version != VERSION:
        raise ProtocolError("bad magic or unsupported version")
    if kind not in (REGISTER, DATA, ACK, HEARTBEAT, ERROR):
        raise ProtocolError("unsupported frame kind")
    if size > MAX_PAYLOAD:
        raise ProtocolError("payload exceeds configured limit")
    expected_size = HEADER.size + size + TAG_BYTES
    if len(record) != expected_size:
        raise ProtocolError("record length does not match header")
    body, supplied_tag = record[:-TAG_BYTES], record[-TAG_BYTES:]
    expected_tag = hmac.new(key, body, hashlib.sha256).digest()
    if not hmac.compare_digest(supplied_tag, expected_tag):
        raise ProtocolError("frame authentication failed")
    return Frame(kind, sequence, record[HEADER.size:-TAG_BYTES], flags)


def issue_worker_ticket(secret: bytes, run_id: str, worker_id: str,
                        ttl_seconds: int = 300, now: int | None = None) -> str:
    if not isinstance(secret, bytes) or len(secret) < 32:
        raise ProtocolError("ticket secret must contain at least 32 bytes")
    if (not isinstance(run_id, str) or not isinstance(worker_id, str)
            or not run_id or not worker_id or len(run_id) > 128 or len(worker_id) > 128):
        raise ProtocolError("invalid run or worker identity")
    if type(ttl_seconds) is not int or not 1 <= ttl_seconds <= 900:
        raise ProtocolError("ticket lifetime must be 1..900 seconds")
    if now is not None and type(now) is not int:
        raise ProtocolError("ticket time must be an integer")
    issued = int(time.time()) if now is None else now
    claims = {"v": 1, "run": run_id, "worker": worker_id,
              "iat": issued, "exp": issued + ttl_seconds}
    payload = json.dumps(claims, sort_keys=True, separators=(",", ":")).encode()
    signature = hmac.new(secret, payload, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(payload + signature).decode("ascii").rstrip("=")


def verify_worker_ticket(ticket: str, secret: bytes, expected_run: str,
                         allowed_workers: set[str], now: int | None = None) -> str:
    if not isinstance(ticket, str) or len(ticket) > MAX_TICKET_BYTES:
        raise ProtocolError("invalid ticket")
    if not isinstance(secret, bytes) or len(secret) < 32:
        raise ProtocolError("ticket secret must contain at least 32 bytes")
    if not isinstance(expected_run, str) or not isinstance(allowed_workers, set):
        raise ProtocolError("invalid expected run or worker allowlist")
    if now is not None and type(now) is not int:
        raise ProtocolError("verification time must be an integer")
    try:
        encoded = ticket.encode("ascii")
        raw = base64.b64decode(
            encoded + b"=" * (-len(encoded) % 4), altchars=b"-_", validate=True
        )
        if len(raw) <= TAG_BYTES:
            raise ValueError("short ticket")
        payload, signature = raw[:-TAG_BYTES], raw[-TAG_BYTES:]
        expected = hmac.new(secret, payload, hashlib.sha256).digest()
        if not hmac.compare_digest(signature, expected):
            raise ProtocolError("ticket authentication failed")
        claims = json.loads(payload)
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        if isinstance(exc, ProtocolError):
            raise
        raise ProtocolError("malformed ticket") from exc
    current = int(time.time()) if now is None else int(now)
    if not isinstance(claims, dict) or set(claims) != {"v", "run", "worker", "iat", "exp"}:
        raise ProtocolError("invalid ticket claims")
    if (type(claims["v"]) is not int or claims["v"] != 1
            or not isinstance(claims["run"], str)
            or claims["run"] != expected_run):
        raise ProtocolError("ticket run/version mismatch")
    if not isinstance(claims["worker"], str) or not isinstance(allowed_workers, set):
        raise ProtocolError("invalid worker identity or allowlist")
    if any(not isinstance(worker, str) for worker in allowed_workers):
        raise ProtocolError("allowlist entries must be strings")
    if claims["worker"] not in allowed_workers:
        raise ProtocolError("worker is not allowlisted")
    if type(claims["iat"]) is not int or type(claims["exp"]) is not int:
        raise ProtocolError("invalid ticket times")
    if claims["iat"] < 0 or claims["exp"] <= claims["iat"]:
        raise ProtocolError("invalid ticket interval")
    if claims["iat"] > current + 30 or claims["exp"] <= current:
        raise ProtocolError("ticket expired or not yet valid")
    if claims["exp"] - claims["iat"] > 900:
        raise ProtocolError("ticket lifetime exceeds policy")
    return claims["worker"]


async def read_frame(reader, key: bytes) -> Frame:
    """Read exactly one bounded frame from an asyncio StreamReader.

    The fixed header is validated before reading the advertised payload, so a
    peer cannot make this helper buffer an unbounded length-prefixed record.
    """
    import asyncio

    try:
        header = await reader.readexactly(HEADER.size)
        magic, version, kind, _flags, _sequence, size = HEADER.unpack(header)
        if magic != MAGIC or version != VERSION:
            raise ProtocolError("bad magic or unsupported version")
        if kind not in (REGISTER, DATA, ACK, HEARTBEAT, ERROR):
            raise ProtocolError("unsupported frame kind")
        if size > MAX_PAYLOAD:
            raise ProtocolError("payload exceeds configured limit")
        tail = await reader.readexactly(size + TAG_BYTES)
    except asyncio.IncompleteReadError as exc:
        raise ProtocolError("truncated stream frame") from exc
    return decode_frame(header + tail, key)


async def write_frame(writer, frame: Frame, key: bytes) -> None:
    """Write one authenticated frame and apply asyncio stream backpressure."""
    packet = encode_frame(frame, key)
    writer.write(packet)
    await writer.drain()
