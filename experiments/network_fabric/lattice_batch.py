#!/usr/bin/env python3
"""Binary MatrixFlow FP4 lattice-batch framing and deterministic reference kernel."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct
from typing import Sequence

MAGIC = b"MFLB"
VERSION = 1
FLAG_RESULT = 0x01
OP_FP4_ADD_MOD16 = 0x01
MAX_FRAME_BYTES = 1024 * 1024
MAX_TILES = 4096
MAX_NODES_PER_TILE = 1_000_000
_HEADER = struct.Struct("!4sBBH16sQII32s")
_TILE_HEADER = struct.Struct("!IHHB3x")


@dataclass(frozen=True)
class LatticeTile:
    tile_id: int
    rows: int
    cols: int
    lhs: tuple[int, ...]
    rhs: tuple[int, ...]


@dataclass(frozen=True)
class LatticeResult:
    tile_id: int
    rows: int
    cols: int
    values: tuple[int, ...]


@dataclass(frozen=True)
class DecodedBatch:
    batch_id: bytes
    sequence: int
    is_result: bool
    tiles: tuple[LatticeTile | LatticeResult, ...]


def _validate_identity(batch_id: bytes, sequence: int) -> None:
    if not isinstance(batch_id, bytes) or len(batch_id) != 16:
        raise ValueError("batch_id must be exactly 16 bytes")
    if type(sequence) is not int or not 0 <= sequence < 2**64:
        raise ValueError("sequence must be an unsigned 64-bit integer")


def _pack_nibbles(values: Sequence[int]) -> bytes:
    packed = bytearray()
    for index in range(0, len(values), 2):
        high = values[index]
        low = values[index + 1] if index + 1 < len(values) else 0
        if type(high) is not int or not 0 <= high <= 15:
            raise ValueError("FP4 values must be integers in 0..15")
        if type(low) is not int or not 0 <= low <= 15:
            raise ValueError("FP4 values must be integers in 0..15")
        packed.append((high << 4) | low)
    return bytes(packed)


def _unpack_nibbles(data: bytes, count: int) -> tuple[int, ...]:
    expected = (count + 1) // 2
    if len(data) != expected:
        raise ValueError("packed FP4 payload length does not match tile shape")
    if count % 2 and data and (data[-1] & 0x0F):
        raise ValueError("unused FP4 padding nibble must be zero")
    values = []
    for byte in data:
        values.extend((byte >> 4, byte & 0x0F))
    return tuple(values[:count])


def _validate_tile(tile: LatticeTile) -> int:
    if type(tile.tile_id) is not int or not 0 <= tile.tile_id < 2**32:
        raise ValueError("tile_id must be an unsigned 32-bit integer")
    if type(tile.rows) is not int or not 1 <= tile.rows <= 65535:
        raise ValueError("rows must be in 1..65535")
    if type(tile.cols) is not int or not 1 <= tile.cols <= 65535:
        raise ValueError("cols must be in 1..65535")
    count = tile.rows * tile.cols
    if count > MAX_NODES_PER_TILE:
        raise ValueError("tile exceeds node-count limit")
    if len(tile.lhs) != count or len(tile.rhs) != count:
        raise ValueError("input arrays must match tile dimensions")
    _pack_nibbles(tile.lhs)
    _pack_nibbles(tile.rhs)
    return count


def _make_frame(flags: int, batch_id: bytes, sequence: int, tile_count: int,
                payload: bytes) -> bytes:
    _validate_identity(batch_id, sequence)
    if flags not in (0, FLAG_RESULT):
        raise ValueError("unsupported batch flags")
    if type(tile_count) is not int or not 1 <= tile_count <= MAX_TILES:
        raise ValueError("tile_count is outside supported limits")
    if len(payload) + _HEADER.size > MAX_FRAME_BYTES:
        raise ValueError("batch exceeds maximum frame size")
    zero_digest_header = _HEADER.pack(
        MAGIC, VERSION, flags, _HEADER.size, batch_id, sequence,
        tile_count, len(payload), bytes(32)
    )
    digest = hashlib.sha256(zero_digest_header + payload).digest()
    header = _HEADER.pack(
        MAGIC, VERSION, flags, _HEADER.size, batch_id, sequence,
        tile_count, len(payload), digest
    )
    return header + payload


def encode_request(tiles: Sequence[LatticeTile], batch_id: bytes,
                   sequence: int) -> bytes:
    items = tuple(tiles)
    if not 1 <= len(items) <= MAX_TILES:
        raise ValueError("a batch must contain 1..MAX_TILES tiles")
    seen = set()
    records = bytearray()
    for tile in items:
        _validate_tile(tile)
        if tile.tile_id in seen:
            raise ValueError("tile IDs must be unique within a batch")
        seen.add(tile.tile_id)
        records.extend(_TILE_HEADER.pack(
            tile.tile_id, tile.rows, tile.cols, OP_FP4_ADD_MOD16
        ))
        records.extend(_pack_nibbles(tile.lhs))
        records.extend(_pack_nibbles(tile.rhs))
    return _make_frame(0, batch_id, sequence, len(items), bytes(records))


def encode_results(tiles: Sequence[LatticeResult], batch_id: bytes,
                   sequence: int) -> bytes:
    items = tuple(tiles)
    if not 1 <= len(items) <= MAX_TILES:
        raise ValueError("a result batch must contain 1..MAX_TILES tiles")
    seen = set()
    records = bytearray()
    for tile in items:
        if type(tile.tile_id) is not int or not 0 <= tile.tile_id < 2**32:
            raise ValueError("tile_id must be an unsigned 32-bit integer")
        if type(tile.rows) is not int or not 1 <= tile.rows <= 65535:
            raise ValueError("rows must be in 1..65535")
        if type(tile.cols) is not int or not 1 <= tile.cols <= 65535:
            raise ValueError("cols must be in 1..65535")
        count = tile.rows * tile.cols
        if count > MAX_NODES_PER_TILE or len(tile.values) != count:
            raise ValueError("result array does not match tile dimensions")
        if tile.tile_id in seen:
            raise ValueError("tile IDs must be unique within a batch")
        seen.add(tile.tile_id)
        records.extend(_TILE_HEADER.pack(
            tile.tile_id, tile.rows, tile.cols, OP_FP4_ADD_MOD16
        ))
        records.extend(_pack_nibbles(tile.values))
    return _make_frame(FLAG_RESULT, batch_id, sequence, len(items), bytes(records))


def decode_frame(frame: bytes) -> DecodedBatch:
    if not isinstance(frame, (bytes, bytearray, memoryview)):
        raise ValueError("frame must be bytes-like")
    frame = bytes(frame)
    if len(frame) < _HEADER.size or len(frame) > MAX_FRAME_BYTES:
        raise ValueError("frame length outside supported limits")
    (magic, version, flags, header_size, batch_id, sequence,
     tile_count, payload_size, digest) = _HEADER.unpack_from(frame)
    if magic != MAGIC or version != VERSION:
        raise ValueError("unknown lattice-batch magic or version")
    if flags not in (0, FLAG_RESULT):
        raise ValueError("unsupported batch flags")
    if header_size != _HEADER.size:
        raise ValueError("unexpected lattice-batch header size")
    if not 1 <= tile_count <= MAX_TILES:
        raise ValueError("tile_count outside supported limits")
    if payload_size != len(frame) - _HEADER.size:
        raise ValueError("frame payload length mismatch")
    payload = frame[_HEADER.size:]
    zero_digest_header = _HEADER.pack(
        magic, version, flags, header_size, batch_id, sequence,
        tile_count, payload_size, bytes(32)
    )
    if hashlib.sha256(zero_digest_header + payload).digest() != digest:
        raise ValueError("lattice-batch checksum mismatch")

    tiles = []
    seen = set()
    offset = 0
    for _ in range(tile_count):
        if len(payload) - offset < _TILE_HEADER.size:
            raise ValueError("truncated tile header")
        tile_id, rows, cols, operation = _TILE_HEADER.unpack_from(payload, offset)
        offset += _TILE_HEADER.size
        if rows == 0 or cols == 0 or rows * cols > MAX_NODES_PER_TILE:
            raise ValueError("invalid tile dimensions")
        if operation != OP_FP4_ADD_MOD16:
            raise ValueError("unsupported lattice tile operation")
        if tile_id in seen:
            raise ValueError("duplicate tile ID in batch")
        seen.add(tile_id)
        count = rows * cols
        packed_size = (count + 1) // 2
        array_count = 1 if flags == FLAG_RESULT else 2
        record_size = packed_size * array_count
        if len(payload) - offset < record_size:
            raise ValueError("truncated lattice tile data")
        first = _unpack_nibbles(payload[offset:offset + packed_size], count)
        offset += packed_size
        if flags == FLAG_RESULT:
            tiles.append(LatticeResult(tile_id, rows, cols, first))
        else:
            second = _unpack_nibbles(payload[offset:offset + packed_size], count)
            offset += packed_size
            tiles.append(LatticeTile(tile_id, rows, cols, first, second))
    if offset != len(payload):
        raise ValueError("unexpected trailing bytes after lattice tiles")
    return DecodedBatch(batch_id, sequence, flags == FLAG_RESULT, tuple(tiles))


def compute_batch(frame: bytes) -> bytes:
    """Reference FP4 tile kernel: elementwise addition modulo 16."""
    batch = decode_frame(frame)
    if batch.is_result:
        raise ValueError("result frames cannot be submitted as work")
    results = tuple(
        LatticeResult(
            tile.tile_id,
            tile.rows,
            tile.cols,
            tuple((left + right) & 0x0F for left, right in zip(tile.lhs, tile.rhs)),
        )
        for tile in batch.tiles
    )
    return encode_results(results, batch.batch_id, batch.sequence)
