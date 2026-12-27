"""Typed MatrixFlow tile envelopes carried inside the existing MF4 TCP frame."""
from __future__ import annotations
import hashlib, json, re, struct
from dataclasses import dataclass
from typing import Any
try:
    from .mf_tcp_protocol import Frame, PEER_DATA
except ImportError:
    from mf_tcp_protocol import Frame, PEER_DATA

ENVELOPE_VERSION = 1
MAX_TILE_BYTES = 8 * 1024 * 1024
MAX_HEADER_BYTES = 16 * 1024
_PREFIX = struct.Struct("!I")
_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,96}$")
_DTYPES = {"fp4", "int4", "int8", "uint8", "fp16", "fp32", "bytes"}

class TileEnvelopeError(ValueError):
    """Malformed or unsafe MFNF tile envelope."""

def _validate_id(name: str, value: str) -> None:
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise TileEnvelopeError(f"{name} must be 1..96 safe identifier characters")

@dataclass(frozen=True)
class TileEnvelope:
    session_id: str
    task_id: str
    source_worker: str
    destination_worker: str
    sequence: int
    tensor_id: str
    tile_index: tuple[int, ...]
    dtype: str
    shape: tuple[int, ...]
    payload: bytes

    def _metadata(self) -> dict[str, Any]:
        for name in ("session_id", "task_id", "source_worker", "destination_worker", "tensor_id"):
            _validate_id(name, getattr(self, name))
        if self.source_worker == self.destination_worker:
            raise TileEnvelopeError("source and destination workers must differ")
        if not isinstance(self.sequence, int) or not 0 <= self.sequence <= 0xFFFFFFFF:
            raise TileEnvelopeError("sequence must be an unsigned 32-bit integer")
        if self.dtype not in _DTYPES:
            raise TileEnvelopeError(f"unsupported dtype: {self.dtype}")
        if not 1 <= len(self.shape) <= 6 or len(self.tile_index) != len(self.shape):
            raise TileEnvelopeError("shape and tile_index must have matching 1..6 dimensions")
        if any(not isinstance(x, int) or x <= 0 for x in self.shape):
            raise TileEnvelopeError("shape dimensions must be positive integers")
        if any(not isinstance(x, int) or x < 0 for x in self.tile_index):
            raise TileEnvelopeError("tile_index coordinates must be non-negative integers")
        payload = bytes(self.payload)
        if len(payload) > MAX_TILE_BYTES:
            raise TileEnvelopeError("tile payload exceeds configured limit")
        return {
            "version": ENVELOPE_VERSION, "session_id": self.session_id,
            "task_id": self.task_id, "source_worker": self.source_worker,
            "destination_worker": self.destination_worker, "sequence": self.sequence,
            "tensor_id": self.tensor_id, "tile_index": list(self.tile_index),
            "dtype": self.dtype, "shape": list(self.shape),
            "payload_bytes": len(payload),
            "payload_sha256": hashlib.sha256(payload).hexdigest(),
        }

    def encode(self) -> bytes:
        payload = bytes(self.payload)
        header = json.dumps(self._metadata(), sort_keys=True, separators=(",", ":")).encode()
        if len(header) > MAX_HEADER_BYTES:
            raise TileEnvelopeError("tile metadata header exceeds configured limit")
        return _PREFIX.pack(len(header)) + header + payload

    @classmethod
    def decode(cls, data: bytes | bytearray | memoryview) -> "TileEnvelope":
        raw = bytes(data)
        if len(raw) < _PREFIX.size:
            raise TileEnvelopeError("truncated tile envelope prefix")
        (header_size,) = _PREFIX.unpack_from(raw)
        if not 1 <= header_size <= MAX_HEADER_BYTES:
            raise TileEnvelopeError("invalid tile metadata header length")
        header_end = _PREFIX.size + header_size
        if len(raw) < header_end:
            raise TileEnvelopeError("truncated tile metadata header")
        try:
            meta = json.loads(raw[_PREFIX.size:header_end].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise TileEnvelopeError("invalid tile metadata JSON") from exc
        required = {"version","session_id","task_id","source_worker","destination_worker",
                    "sequence","tensor_id","tile_index","dtype","shape","payload_bytes","payload_sha256"}
        if not isinstance(meta, dict) or set(meta) != required:
            raise TileEnvelopeError("tile metadata fields do not match protocol schema")
        if meta["version"] != ENVELOPE_VERSION:
            raise TileEnvelopeError("unsupported tile envelope version")
        payload = raw[header_end:]
        if not isinstance(meta["payload_bytes"], int) or meta["payload_bytes"] != len(payload):
            raise TileEnvelopeError("tile payload length mismatch")
        if len(payload) > MAX_TILE_BYTES:
            raise TileEnvelopeError("tile payload exceeds configured limit")
        if not isinstance(meta["payload_sha256"], str) or hashlib.sha256(payload).hexdigest() != meta["payload_sha256"]:
            raise TileEnvelopeError("tile payload SHA-256 mismatch")
        if not isinstance(meta["tile_index"], list) or not isinstance(meta["shape"], list):
            raise TileEnvelopeError("tile_index and shape must be arrays")
        try:
            envelope = cls(meta["session_id"], meta["task_id"], meta["source_worker"],
                meta["destination_worker"], meta["sequence"], meta["tensor_id"],
                tuple(meta["tile_index"]), meta["dtype"], tuple(meta["shape"]), payload)
            envelope._metadata()
        except (TypeError, KeyError) as exc:
            raise TileEnvelopeError("invalid tile metadata values") from exc
        return envelope

def to_mf4_frame(envelope: TileEnvelope, peer_id: int) -> Frame:
    """Wrap an MFNF envelope in the existing checksummed MF4 PEER_DATA frame."""
    return Frame(PEER_DATA, peer_id, envelope.sequence, envelope.encode())

def from_mf4_frame(frame: Frame, expected_peer_id: int | None = None) -> TileEnvelope:
    """Decode a PEER_DATA frame and cross-check its transport sequence/identity."""
    if frame.frame_type != PEER_DATA:
        raise TileEnvelopeError("MFNF tile must arrive in a PEER_DATA frame")
    if expected_peer_id is not None and frame.peer_id != expected_peer_id:
        raise TileEnvelopeError("MF4 peer identity does not match expected sender")
    envelope = TileEnvelope.decode(frame.payload)
    if envelope.sequence != frame.sequence:
        raise TileEnvelopeError("MF4 sequence and tile envelope sequence differ")
    return envelope
