"""MatrixFlow experimental TCP framing and FP4 packing helpers.

This is a standalone experiment module, not a package dependency.
The transport is stream-safe: frames are length-prefixed and SHA-256 checked.\nThe persistent worker integration workflow exercises this module across runners.
"""
from __future__ import annotations

import hashlib
import socket
import struct
from dataclasses import dataclass

MAGIC = b"MF4!"
VERSION = 1
MAX_PAYLOAD = 16 * 1024 * 1024
_HEADER = struct.Struct("!4sBBHHII32s")

HELLO = 1
HEARTBEAT = 2
TASK = 3
TASK_REQUEST = 9
RESULT = 4
ACK = 5
PEER_DATA = 6
PEER_ACK = 7
DONE = 8
ERROR = 255


class ProtocolError(Exception):
    """Raised when a peer sends a malformed or invalid frame."""


@dataclass(frozen=True)
class Frame:
    frame_type: int
    peer_id: int
    sequence: int
    payload: bytes
    flags: int = 0


def recv_exact(sock: socket.socket, size: int) -> bytes:
    """Read exactly size bytes from a TCP stream or raise EOFError."""
    if size < 0:
        raise ValueError("size must be non-negative")
    chunks = bytearray()
    while len(chunks) < size:
        part = sock.recv(size - len(chunks))
        if not part:
            raise EOFError(f"stream ended after {len(chunks)} of {size} bytes")
        chunks.extend(part)
    return bytes(chunks)


def encode_frame(frame: Frame) -> bytes:
    payload = bytes(frame.payload)
    if not 0 <= frame.frame_type <= 255:
        raise ValueError("frame_type must fit in one byte")
    if not 0 <= frame.peer_id <= 65535:
        raise ValueError("peer_id must fit in two bytes")
    if not 0 <= frame.sequence <= 0xFFFFFFFF:
        raise ValueError("sequence must fit in four bytes")
    if not 0 <= frame.flags <= 65535:
        raise ValueError("flags must fit in two bytes")
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("payload exceeds MAX_PAYLOAD")
    digest = hashlib.sha256(payload).digest()
    header = _HEADER.pack(
        MAGIC, VERSION, frame.frame_type, frame.flags,
        frame.peer_id, frame.sequence, len(payload), digest
    )
    return header + payload


def send_frame(sock: socket.socket, frame: Frame) -> None:
    """Send one complete frame; sendall handles partial TCP writes."""
    sock.sendall(encode_frame(frame))


def recv_frame(sock: socket.socket) -> Frame:
    """Receive one complete frame and validate its payload checksum."""
    header = recv_exact(sock, _HEADER.size)
    magic, version, frame_type, flags, peer_id, sequence, length, digest = _HEADER.unpack(header)
    if magic != MAGIC:
        raise ProtocolError("invalid MatrixFlow frame magic")
    if version != VERSION:
        raise ProtocolError(f"unsupported protocol version: {version}")
    if length > MAX_PAYLOAD:
        raise ProtocolError(f"payload length {length} exceeds limit")
    payload = recv_exact(sock, length)
    if hashlib.sha256(payload).digest() != digest:
        raise ProtocolError("payload SHA-256 mismatch")
    return Frame(frame_type, peer_id, sequence, payload, flags)


def pack_fp4(values) -> bytes:
    """Pack 4-bit values, high nibble first; odd final low nibble is zero."""
    values = list(values)
    packed = bytearray()
    for i in range(0, len(values), 2):
        high = values[i]
        low = values[i + 1] if i + 1 < len(values) else 0
        if not 0 <= high <= 15 or not 0 <= low <= 15:
            raise ValueError("FP4 values must be in range 0..15")
        packed.append((high << 4) | low)
    return bytes(packed)


def unpack_fp4(data: bytes, node_count: int) -> list[int]:
    """Unpack exactly node_count FP4 values from a packed byte stream."""
    if node_count < 0:
        raise ValueError("node_count must be non-negative")
    expected_bytes = (node_count + 1) // 2
    if len(data) != expected_bytes:
        raise ProtocolError(f"expected {expected_bytes} packed bytes, got {len(data)}")
    values = []
    for byte in data:
        values.extend((byte >> 4, byte & 15))
    if node_count & 1:
        if values[-1] != 0:
            raise ProtocolError("non-zero padding nibble in odd-length FP4 payload")
    return values[:node_count]
