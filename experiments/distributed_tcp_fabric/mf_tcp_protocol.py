"""MatrixFlow experimental TCP framing and FP4 packing helpers.

The wire format remains compatible with the original Python implementation.
When libmf_tcp_native.so is present, socket framing and nibble packing use
the native C fast path; otherwise the portable Python implementation is used.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import socket
import struct
from dataclasses import dataclass
from pathlib import Path

MAGIC = b"MF4!"
VERSION = 1
MAX_PAYLOAD = 16 * 1024 * 1024
MAX_BATCH_BYTES = 16 * 1024 * 1024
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
MEMORY_PUT = 20
MEMORY_GET = 21
MEMORY_VALUE = 22
MEMORY_ACK = 23
MEMORY_MISS = 24
SERVICE_DISCOVER = 40
SERVICE_LIST = 41
SERVICE_MISS = 42
SERVICE_CALL = 43
SERVICE_REQUEST = 44
SERVICE_RESULT = 45
SERVICE_ERROR = 46
ERROR = 255


class ProtocolError(Exception):
    """Raised when a peer sends a malformed or invalid frame."""


@dataclass(frozen=True)
class Frame:
    frame_type: int
    peer_id: int
    sequence: int
    payload: bytes | memoryview
    flags: int = 0


def _load_native():
    library_path = Path(__file__).with_name("libmf_tcp_native.so")
    if not library_path.is_file():
        return None
    try:
        library = ctypes.CDLL(str(library_path), use_errno=True)
        library.mf_send_frame.argtypes = [
            ctypes.c_int, ctypes.c_uint8, ctypes.c_uint16, ctypes.c_uint16,
            ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
        ]
        library.mf_send_frame.restype = ctypes.c_int
        library.mf_send_raw.argtypes = [
            ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
        ]
        library.mf_send_raw.restype = ctypes.c_int
        library.mf_recv_frame_into.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
        ]
        library.mf_recv_frame_into.restype = ctypes.c_int
        library.mf_generate_fp4_packed.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        library.mf_generate_fp4_packed.restype = ctypes.c_int
        library.mf_transform_fp4_packed.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint16,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ]
        library.mf_transform_fp4_packed.restype = ctypes.c_int
        library.mf_recv_frame.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16), ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint32), ctypes.c_int,
        ]
        library.mf_recv_frame.restype = ctypes.c_int
        library.mf_free.argtypes = [ctypes.c_void_p]
        library.mf_free.restype = None
        library.mf_pack_fp4.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32,
        ]
        library.mf_pack_fp4.restype = ctypes.c_int
        library.mf_unpack_fp4.argtypes = [
            ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_void_p, ctypes.c_uint32,
        ]
        library.mf_unpack_fp4.restype = ctypes.c_int
        return library
    except (OSError, AttributeError):
        return None


_NATIVE = _load_native()
NATIVE_ENABLED = _NATIVE is not None


def native_transport_info() -> str:
    return "native-c" if NATIVE_ENABLED else "python-fallback"


def _timeout_ms(sock: socket.socket) -> int:
    timeout = sock.gettimeout()
    if timeout is None:
        return -1
    return max(0, int(timeout * 1000))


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


def send_frame_python(sock: socket.socket, frame: Frame) -> None:
    """Reference Python implementation used by fallback and benchmarks."""
    sock.sendall(encode_frame(frame))


def recv_frame_python(sock: socket.socket) -> Frame:
    """Reference Python implementation used by fallback and benchmarks."""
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


def send_frame(sock: socket.socket, frame: Frame) -> None:
    """Send one complete frame using native C when available."""
    if _NATIVE is None:
        send_frame_python(sock, frame)
        return

    payload = bytes(frame.payload)
    if not 0 <= frame.frame_type <= 255 or not 0 <= frame.peer_id <= 65535:
        raise ValueError("frame type or peer ID is outside protocol bounds")
    if not 0 <= frame.sequence <= 0xFFFFFFFF or not 0 <= frame.flags <= 65535:
        raise ValueError("sequence or flags are outside protocol bounds")
    if len(payload) > MAX_PAYLOAD:
        raise ValueError("payload exceeds MAX_PAYLOAD")
    payload_pointer = ctypes.c_char_p(payload) if payload else None
    rc = _NATIVE.mf_send_frame(
        sock.fileno(), frame.frame_type, frame.flags, frame.peer_id,
        frame.sequence, payload_pointer, len(payload), _timeout_ms(sock),
    )
    if rc != 0:
        error_number = ctypes.get_errno() or 5
        raise OSError(error_number, os.strerror(error_number))


def send_frames_python(sock: socket.socket, frames) -> None:
    """Send a bounded group of frames in one contiguous socket write."""
    encoded = [encode_frame(frame) for frame in frames]
    total_bytes = sum(map(len, encoded))
    if total_bytes > MAX_BATCH_BYTES:
        raise ValueError("frame batch exceeds MAX_BATCH_BYTES")
    if encoded:
        sock.sendall(b"".join(encoded))


def send_frames(sock: socket.socket, frames) -> None:
    """Send several complete frames in one native write, with Python fallback."""
    encoded = [encode_frame(frame) for frame in frames]
    total_bytes = sum(map(len, encoded))
    if total_bytes > MAX_BATCH_BYTES:
        raise ValueError("frame batch exceeds MAX_BATCH_BYTES")
    if not encoded:
        return

    batch = b"".join(encoded)
    if _NATIVE is None:
        sock.sendall(batch)
        return

    rc = _NATIVE.mf_send_raw(
        sock.fileno(), ctypes.c_char_p(batch), len(batch), _timeout_ms(sock),
    )
    if rc != 0:
        error_number = ctypes.get_errno() or 5
        raise OSError(error_number, os.strerror(error_number))


def recv_frame(sock: socket.socket) -> Frame:
    """Receive and integrity-check one frame using native C when available."""
    if _NATIVE is None:
        return recv_frame_python(sock)

    frame_type = ctypes.c_uint8()
    flags = ctypes.c_uint16()
    peer_id = ctypes.c_uint16()
    sequence = ctypes.c_uint32()
    payload_pointer = ctypes.c_void_p()
    payload_length = ctypes.c_uint32()
    rc = _NATIVE.mf_recv_frame(
        sock.fileno(), ctypes.byref(frame_type), ctypes.byref(flags),
        ctypes.byref(peer_id), ctypes.byref(sequence),
        ctypes.byref(payload_pointer), ctypes.byref(payload_length), _timeout_ms(sock),
    )

    if rc == -2:
        raise EOFError("TCP peer closed the connection")
    if rc == -3:
        raise EOFError("TCP stream ended in the middle of a frame")
    if rc == -4:
        raise ProtocolError("invalid MatrixFlow frame magic or version")
    if rc == -5:
        raise ProtocolError("frame payload exceeds MAX_PAYLOAD")
    if rc == -6:
        raise ProtocolError("payload SHA-256 mismatch")
    if rc != 0:
        error_number = ctypes.get_errno() or 5
        raise OSError(error_number, os.strerror(error_number))

    try:
        payload = ctypes.string_at(payload_pointer, payload_length.value) if payload_length.value else b""
    finally:
        if payload_pointer.value:
            _NATIVE.mf_free(payload_pointer)

    return Frame(
        frame_type.value, peer_id.value, sequence.value, payload, flags.value
    )


def _writable_buffer(buffer):
    view = memoryview(buffer)
    if view.readonly or not view.contiguous:
        raise ValueError("buffer must be writable and contiguous")
    view = view.cast("B")
    array_type = ctypes.c_ubyte * len(view)
    pointer = array_type.from_buffer(view) if len(view) else None
    return view, pointer


def recv_frame_into(sock: socket.socket, buffer: bytearray | memoryview) -> Frame:
    """Receive and authenticate a frame directly into caller-owned memory."""
    view, pointer = _writable_buffer(buffer)
    if _NATIVE is None:
        frame = recv_frame_python(sock)
        if len(frame.payload) > len(view):
            raise ProtocolError("receive slab is too small for frame payload")
        view[:len(frame.payload)] = frame.payload
        return Frame(frame.frame_type, frame.peer_id, frame.sequence, view[:len(frame.payload)], frame.flags)

    frame_type = ctypes.c_uint8()
    flags = ctypes.c_uint16()
    peer_id = ctypes.c_uint16()
    sequence = ctypes.c_uint32()
    payload_length = ctypes.c_uint32()
    rc = _NATIVE.mf_recv_frame_into(
        sock.fileno(), ctypes.byref(frame_type), ctypes.byref(flags),
        ctypes.byref(peer_id), ctypes.byref(sequence),
        pointer, len(view), ctypes.byref(payload_length), _timeout_ms(sock),
    )
    if rc == -2:
        raise EOFError("TCP peer closed the connection")
    if rc == -3:
        raise EOFError("TCP stream ended in the middle of a frame")
    if rc == -4:
        raise ProtocolError("invalid MatrixFlow frame magic or version")
    if rc == -5:
        raise ProtocolError("frame payload exceeds MAX_PAYLOAD")
    if rc == -6:
        raise ProtocolError("payload SHA-256 mismatch")
    if rc == -7:
        raise ProtocolError("receive slab is too small for frame payload")
    if rc != 0:
        error_number = ctypes.get_errno() or 5
        raise OSError(error_number, os.strerror(error_number))
    return Frame(
        frame_type.value, peer_id.value, sequence.value,
        view[:payload_length.value], flags.value,
    )


def send_frame_buffer(
    sock: socket.socket,
    frame_type: int,
    peer_id: int,
    sequence: int,
    payload: bytearray | memoryview,
    flags: int = 0,
) -> None:
    """Send a frame directly from caller-owned contiguous memory."""
    view = memoryview(payload)
    if not view.contiguous:
        raise ValueError("payload buffer must be contiguous")
    view = view.cast("B")
    if len(view) > MAX_PAYLOAD:
        raise ValueError("payload exceeds MAX_PAYLOAD")
    if _NATIVE is None:
        send_frame_python(sock, Frame(frame_type, peer_id, sequence, bytes(view), flags))
        return
    if not 0 <= frame_type <= 255 or not 0 <= peer_id <= 65535:
        raise ValueError("frame type or peer ID is outside protocol bounds")
    if not 0 <= sequence <= 0xFFFFFFFF or not 0 <= flags <= 65535:
        raise ValueError("sequence or flags are outside protocol bounds")

    array_type = ctypes.c_ubyte * len(view)
    pointer = array_type.from_buffer(view) if len(view) else None
    rc = _NATIVE.mf_send_frame(
        sock.fileno(), frame_type, flags, peer_id, sequence,
        pointer, len(view), _timeout_ms(sock),
    )
    if rc != 0:
        error_number = ctypes.get_errno() or 5
        raise OSError(error_number, os.strerror(error_number))


def generate_fp4_pattern_into(buffer: bytearray | memoryview, node_count: int, seed: int) -> int:
    """Generate the deterministic packed MatrixFlow FP4 pattern in caller memory."""
    view, pointer = _writable_buffer(buffer)
    required = (node_count + 1) // 2
    if node_count < 0 or len(view) < required:
        raise ValueError("FP4 output slab is too small")
    if _NATIVE is None:
        for index in range(0, node_count, 2):
            high = (index * 13 + seed * 3 + 7) & 15
            low = ((index + 1) * 13 + seed * 3 + 7) & 15 if index + 1 < node_count else 0
            view[index // 2] = (high << 4) | low
        return required
    rc = _NATIVE.mf_generate_fp4_packed(pointer, node_count, seed, len(view))
    if rc != 0:
        raise ValueError("native FP4 pattern generation failed")
    return required


def transform_fp4_packed_into(
    source: bytes | bytearray | memoryview,
    destination: bytearray | memoryview,
    node_count: int,
    worker_id: int,
    sequence: int,
) -> int:
    """Apply MatrixFlow's FP4 transform directly between packed memory slabs."""
    source_view = memoryview(source).cast("B")
    destination_view, destination_pointer = _writable_buffer(destination)
    required = (node_count + 1) // 2
    if len(source_view) != required or len(destination_view) < required:
        raise ValueError("packed FP4 input/output slab has the wrong size")
    if _NATIVE is None:
        unpacked = unpack_fp4(source_view, node_count)
        transformed = [(v * v + 3 * v + worker_id + sequence) & 15 for v in unpacked]
        packed = pack_fp4(transformed)
        destination_view[:required] = packed
        return required
    source_array_type = ctypes.c_ubyte * len(source_view)
    source_pointer = source_array_type.from_buffer(source_view) if len(source_view) else None
    rc = _NATIVE.mf_transform_fp4_packed(
        source_pointer, destination_pointer, node_count, worker_id, sequence,
        len(source_view), len(destination_view),
    )
    if rc != 0:
        raise ValueError("native packed FP4 transform failed")
    return required


def pack_fp4(values) -> bytes:
    """Pack 4-bit values, high nibble first; odd final low nibble is zero."""
    values = list(values)
    if _NATIVE is None:
        packed = bytearray()
        for i in range(0, len(values), 2):
            high = values[i]
            low = values[i + 1] if i + 1 < len(values) else 0
            if not 0 <= high <= 15 or not 0 <= low <= 15:
                raise ValueError("FP4 values must be in range 0..15")
            packed.append((high << 4) | low)
        return bytes(packed)

    raw = bytes(values)
    output_length = (len(values) + 1) // 2
    output = ctypes.create_string_buffer(output_length)
    rc = _NATIVE.mf_pack_fp4(
        ctypes.c_char_p(raw), len(values), output, output_length,
    )
    if rc != 0:
        raise ValueError("FP4 values must be in range 0..15")
    return output.raw[:output_length]


def unpack_fp4(data: bytes, node_count: int) -> list[int]:
    """Unpack exactly node_count FP4 values from a packed byte stream."""
    if node_count < 0:
        raise ValueError("node_count must be non-negative")
    packed = bytes(data)
    expected_bytes = (node_count + 1) // 2
    if len(packed) != expected_bytes:
        raise ProtocolError(f"expected {expected_bytes} packed bytes, got {len(packed)}")

    if _NATIVE is None:
        values = []
        for byte in packed:
            values.extend((byte >> 4, byte & 15))
        if node_count & 1:
            if values[-1] != 0:
                raise ProtocolError("non-zero padding nibble in odd-length FP4 payload")
        return values[:node_count]

    output = (ctypes.c_uint8 * node_count)()
    rc = _NATIVE.mf_unpack_fp4(
        ctypes.c_char_p(packed), len(packed), node_count, output, node_count,
    )
    if rc == -1:
        raise ProtocolError("non-zero padding nibble in odd-length FP4 payload")
    if rc != 0:
        raise ProtocolError("invalid FP4 packed buffer")
    return list(output)
