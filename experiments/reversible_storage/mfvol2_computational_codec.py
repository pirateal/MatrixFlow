#!/usr/bin/env python3
"""MFVOL2 Stage 2A: bounded, deterministic seed/formula/residual codec.

This module is deliberately a closed registry. Volume data selects a numeric
formula ID; it cannot name Python modules, functions, shell commands or code.
The codec is an exact representation candidate, not a general compressor.
"""
from __future__ import annotations

import hashlib
import struct

BLOCK_BYTES = 256 * 1024
SEED_BYTES = 256
MAX_RESIDUAL_BYTES = BLOCK_BYTES * 2 + 16
FORMULA_LATTICE_V1 = 1
ENVELOPE = struct.Struct("<4sBHI")
ENVELOPE_MAGIC = b"MFC2"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def expand_lattice_v1(seed: bytes, length: int) -> bytes:
    if len(seed) != SEED_BYTES:
        raise ValueError("formula 1 requires a 256-byte seed")
    if type(length) is not int or not 0 <= length <= BLOCK_BYTES:
        raise ValueError("logical length is outside the 256 KiB limit")
    out = bytearray(length)
    out[:min(SEED_BYTES, length)] = seed[:min(SEED_BYTES, length)]
    for i in range(SEED_BYTES, length):
        x = i & 255
        up = out[i - 256]
        left = out[i - 1] if x else up
        upper_left = out[i - 257] if x else up
        out[i] = (3 * left + 5 * up + 7 * upper_left + 11) & 255
    return bytes(out)


def _put_varint(value: int) -> bytes:
    if type(value) is not int or value < 0:
        raise ValueError("varint must be a non-negative integer")
    result = bytearray()
    while value >= 128:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def _get_varint(data: bytes, offset: int, maximum: int) -> tuple[int, int]:
    value = 0
    shift = 0
    start = offset
    while True:
        if offset >= len(data) or shift > 28:
            raise ValueError("truncated or oversized residual varint")
        byte = data[offset]
        offset += 1
        value |= (byte & 127) << shift
        if byte < 128:
            break
        shift += 7
    if value > maximum or data[start:offset] != _put_varint(value):
        raise ValueError("non-canonical or out-of-range residual varint")
    return value, offset


def make_residual(reference: bytes, source: bytes) -> bytes:
    if len(reference) != len(source):
        raise ValueError("reference/source length mismatch")
    changes = [(i, a ^ b) for i, (a, b) in enumerate(zip(reference, source)) if a != b]
    out = bytearray(_put_varint(len(changes)))
    previous = -1
    for position, delta in changes:
        out += _put_varint(position - previous)
        out.append(delta)
        previous = position
    return bytes(out)


def apply_residual(reference: bytes, residual: bytes) -> bytes:
    if len(reference) > BLOCK_BYTES or len(residual) > MAX_RESIDUAL_BYTES:
        raise ValueError("residual input exceeds configured limits")
    count, offset = _get_varint(residual, 0, len(reference))
    output = bytearray(reference)
    previous = -1
    for _ in range(count):
        delta_position, offset = _get_varint(residual, offset, len(reference))
        position = previous + delta_position
        if position <= previous or position >= len(output) or offset >= len(residual):
            raise ValueError("invalid residual position or missing XOR byte")
        output[position] ^= residual[offset]
        offset += 1
        previous = position
    if offset != len(residual):
        raise ValueError("trailing residual bytes")
    return bytes(output)


def encode_candidate(source: bytes, seed: bytes, formula_id: int = FORMULA_LATTICE_V1) -> dict:
    """Return a fully accounted candidate; no candidate is accepted implicitly."""
    if len(source) > BLOCK_BYTES:
        raise ValueError("logical block exceeds 256 KiB")
    if formula_id != FORMULA_LATTICE_V1:
        raise ValueError("unknown formula registry ID")
    generated = expand_lattice_v1(seed, len(source))
    residual = make_residual(generated, source)
    payload = ENVELOPE.pack(ENVELOPE_MAGIC, formula_id, len(seed), len(residual)) + seed + residual
    reconstructed = decode_candidate(payload, len(source))
    if reconstructed != source:
        raise AssertionError("internal exact-reconstruction check failed")
    return {
        "payload": payload,
        "raw_bytes": len(source),
        "encoded_payload_bytes": len(payload),
        "exact": True,
        "source_sha256": sha256(source),
        "reconstructed_sha256": sha256(reconstructed),
        "formula_id": formula_id,
        "seed_bytes": len(seed),
        "residual_bytes": len(residual),
        "saves_payload_bytes": len(payload) < len(source),
    }


def decode_candidate(payload: bytes, logical_length: int) -> bytes:
    if type(logical_length) is not int or not 0 <= logical_length <= BLOCK_BYTES:
        raise ValueError("logical length is outside the 256 KiB limit")
    if len(payload) < ENVELOPE.size:
        raise ValueError("truncated computational envelope")
    magic, formula_id, seed_length, residual_length = ENVELOPE.unpack_from(payload)
    if magic != ENVELOPE_MAGIC:
        raise ValueError("invalid computational envelope")
    if formula_id != FORMULA_LATTICE_V1:
        raise ValueError("formula ID is not in the closed registry")
    if seed_length != SEED_BYTES or residual_length > MAX_RESIDUAL_BYTES:
        raise ValueError("seed or residual length exceeds formula limits")
    expected = ENVELOPE.size + seed_length + residual_length
    if len(payload) != expected:
        raise ValueError("computational envelope length mismatch")
    seed_start = ENVELOPE.size
    seed = payload[seed_start:seed_start + seed_length]
    residual = payload[seed_start + seed_length:]
    generated = expand_lattice_v1(seed, logical_length)
    return apply_residual(generated, residual)


def choose_representation(source: bytes, seed: bytes) -> dict:
    """Choose computed only when its complete payload beats raw bytes."""
    candidate = encode_candidate(source, seed)
    if candidate["encoded_payload_bytes"] < len(source):
        return {"representation": "seed-formula-residual", **candidate}
    return {
        "representation": "raw",
        "payload": bytes(source),
        "raw_bytes": len(source),
        "encoded_payload_bytes": len(source),
        "exact": True,
        "source_sha256": sha256(source),
        "reconstructed_sha256": sha256(source),
        "saves_payload_bytes": False,
    }
