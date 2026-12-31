"""Canonical unsigned-integer-byte <-> Babylonian base-60 digit mapping.

Source bytes are minimal unsigned big-endian integers: zero is exactly b"\\x00",
and positive values have no leading zero byte. Destination bytes are
most-significant-first base-60 digits, each stored in one byte in 0..59.
"""
from __future__ import annotations

from mapping_contract import MappingDescriptor, MappingProperties, MappingRegistry
from s60_unsigned_add import decode_integer, encode_integer


MAPPING_ID = "matrixflow.mapping.uint-be-to-s60-msd-v1"


def decode_canonical_unsigned_be(payload: bytes) -> int:
    if not isinstance(payload, bytes):
        raise TypeError("integer payload must be bytes")
    if not payload:
        raise ValueError("canonical integer encoding cannot be empty")
    if len(payload) > 1 and payload[0] == 0:
        raise ValueError("non-canonical integer encoding: leading zero byte")
    return int.from_bytes(payload, "big", signed=False)


def encode_canonical_unsigned_be(value: int) -> bytes:
    if not isinstance(value, int) or value < 0:
        raise ValueError("value must be a non-negative integer")
    width = max(1, (value.bit_length() + 7) // 8)
    return value.to_bytes(width, "big", signed=False)


def unsigned_be_to_s60(payload: bytes) -> bytes:
    value = decode_canonical_unsigned_be(payload)
    return bytes(encode_integer(value))


def s60_to_unsigned_be(payload: bytes) -> bytes:
    if not isinstance(payload, bytes):
        raise TypeError("S60 payload must be bytes")
    if not payload:
        raise ValueError("S60 digit sequence cannot be empty")
    digits = tuple(payload)
    value = decode_integer(digits)
    # S60 digit sequences also have one canonical spelling per integer.
    if tuple(digits) != encode_integer(value):
        raise ValueError("non-canonical S60 digit sequence")
    return encode_canonical_unsigned_be(value)


def make_unsigned_integer_s60_mapping_registry() -> MappingRegistry:
    descriptor = MappingDescriptor(
        mapping_id=MAPPING_ID,
        source_domain="canonical-unsigned-big-endian-integer-bytes",
        destination_domain="canonical-most-significant-first-base60-digit-bytes",
        version="1.0",
        properties=MappingProperties(
            bijective=True,
            injective=True,
            surjective=True,
            lossy=False,
            inverse_available=True,
        ),
    )
    registry = MappingRegistry()
    registry.register(descriptor, unsigned_be_to_s60, s60_to_unsigned_be)
    return registry
