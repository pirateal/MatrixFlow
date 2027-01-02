#!/usr/bin/env python3
"""Authenticated MatrixFlow relay frames for distributed 3D CA halo traffic.

The Cloudflare relay authenticates the persistent WSS session with its bearer
token. This layer additionally authenticates each application frame, binds it
to a run/generation/route, checks payload length and SHA-256, and rejects
replayed sequence numbers. It deliberately contains no GitHub-artifact logic.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
from dataclasses import dataclass, field

MAX_FRAME_BYTES = 2 * 1024 * 1024
_PEER = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def _canonical(value: dict) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def encode_frame(*, key: bytes, run_id: str, generation: int, source: str,
                 destination: str, sequence: int, payload: bytes,
                 message_type: str = "halo") -> bytes:
    if not key:
        raise ValueError("empty_frame_authentication_key")
    if not _PEER.fullmatch(source) or not _PEER.fullmatch(destination):
        raise ValueError("invalid_peer_identifier")
    if not isinstance(run_id, str) or not run_id or len(run_id) > 128:
        raise ValueError("invalid_run_id")
    if type(generation) is not int or generation < 0:
        raise ValueError("invalid_generation")
    if type(sequence) is not int or sequence < 0:
        raise ValueError("invalid_sequence")
    if message_type not in {"halo", "partition_result", "ack"}:
        raise ValueError("invalid_message_type")
    body = bytes(payload)
    if len(body) > MAX_FRAME_BYTES:
        raise ValueError("frame_payload_too_large")
    header = {
        "version": 1, "type": message_type, "run_id": run_id,
        "generation": generation, "from": source, "to": destination,
        "sequence": sequence, "message_id": secrets.token_hex(16),
        "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest(),
    }
    header["hmac_sha256"] = hmac.new(key, _canonical(header) + b"\\n" + body,
                                      hashlib.sha256).hexdigest()
    return _canonical(header) + b"\\n" + body


@dataclass
class FrameReceiver:
    key: bytes
    run_id: str
    local_peer: str
    expected_peers: set[str]
    last_sequence: dict[tuple[str, int, str], int] = field(default_factory=dict)
    seen_ids: set[str] = field(default_factory=set)

    def decode(self, frame: bytes) -> tuple[dict, bytes]:
        if not isinstance(frame, (bytes, bytearray)) or len(frame) > MAX_FRAME_BYTES + 4096:
            raise ValueError("invalid_or_oversized_frame")
        boundary = frame.find(b"\\n")
        if boundary < 2:
            raise ValueError("malformed_frame_header")
        try:
            header = json.loads(frame[:boundary].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("invalid_frame_header") from exc
        body = bytes(frame[boundary + 1:])
        required = {"version", "type", "run_id", "generation", "from", "to",
                    "sequence", "message_id", "bytes", "sha256", "hmac_sha256"}
        if not isinstance(header, dict) or set(header) != required:
            raise ValueError("invalid_frame_fields")
        supplied_mac = header.pop("hmac_sha256")
        if header["version"] != 1 or header["type"] not in {"halo", "partition_result", "ack"}:
            raise ValueError("unsupported_frame_version_or_type")
        if header["run_id"] != self.run_id or header["to"] != self.local_peer:
            raise ValueError("frame_run_or_destination_mismatch")
        source = header["from"]
        if source not in self.expected_peers or not _PEER.fullmatch(source):
            raise ValueError("unexpected_frame_source")
        if type(header["generation"]) is not int or header["generation"] < 0:
            raise ValueError("invalid_generation")
        if type(header["sequence"]) is not int or header["sequence"] < 0:
            raise ValueError("invalid_sequence")
        if header["bytes"] != len(body) or len(body) > MAX_FRAME_BYTES:
            raise ValueError("frame_length_mismatch")
        if not hmac.compare_digest(header["sha256"], hashlib.sha256(body).hexdigest()):
            raise ValueError("frame_digest_mismatch")
        expected = hmac.new(self.key, _canonical(header) + b"\\n" + body,
                            hashlib.sha256).hexdigest()
        if not isinstance(supplied_mac, str) or not hmac.compare_digest(supplied_mac, expected):
            raise ValueError("frame_authentication_failed")
        message_id = header["message_id"]
        if not isinstance(message_id, str) or message_id in self.seen_ids:
            raise ValueError("frame_replay_detected")
        stream = (source, header["generation"], header["type"])
        previous = self.last_sequence.get(stream, -1)
        if header["sequence"] <= previous:
            raise ValueError("frame_sequence_replay")
        self.last_sequence[stream] = header["sequence"]
        self.seen_ids.add(message_id)
        header["hmac_sha256"] = supplied_mac
        return header, body
