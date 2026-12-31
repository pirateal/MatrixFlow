"""Alternative storage and carry-table strategies for S60 digits.

These are modern implementation experiments, not historical Babylonian
notation. Packed-six-bit digits use values 0..59 and reserve 60..63.
"""
from __future__ import annotations
from typing import Sequence

BASE = 60
MASK6 = 0x3F


def validate_digits(digits: Sequence[int]) -> None:
    if not digits:
        raise ValueError("at least one digit is required")
    if any(not isinstance(d, int) or d < 0 or d >= BASE for d in digits):
        raise ValueError("S60 digits must be integers in 0..59")


def pack_six(digits: Sequence[int]) -> bytes:
    """Pack big-endian six-bit digits into a minimal byte string."""
    validate_digits(digits)
    accumulator = 0
    bits = 0
    out = bytearray()
    for digit in digits:
        accumulator = (accumulator << 6) | digit
        bits += 6
        while bits >= 8:
            bits -= 8
            out.append((accumulator >> bits) & 0xFF)
            accumulator &= (1 << bits) - 1 if bits else 0
    if bits:
        out.append((accumulator << (8 - bits)) & 0xFF)
    return bytes(out)


def unpack_six(data: bytes, count: int) -> tuple[int, ...]:
    """Unpack exactly count digits; reject truncation and invalid 60..63."""
    if count < 0:
        raise ValueError("count must be non-negative")
    required = (count * 6 + 7) // 8
    if len(data) != required:
        raise ValueError(f"expected {required} bytes for {count} digits")
    accumulator = 0
    bits = 0
    out = []
    for byte in data:
        accumulator = (accumulator << 8) | byte
        bits += 8
        while bits >= 6 and len(out) < count:
            bits -= 6
            digit = (accumulator >> bits) & MASK6
            if digit >= BASE:
                raise ValueError(f"reserved six-bit digit: {digit}")
            out.append(digit)
            accumulator &= (1 << bits) - 1 if bits else 0
    if len(out) != count:
        raise ValueError("packed input ended before all digits were decoded")
    if bits and accumulator != 0:
        raise ValueError("non-zero padding bits")
    return tuple(out)


def build_add_table() -> tuple[tuple[tuple[int, int], ...], ...]:
    """table[a][b][carry] -> (digit, carry_out), all 7,200 states."""
    return tuple(
        tuple(
            tuple(((a + b + carry) % BASE, (a + b + carry) // BASE)
                  for carry in (0, 1))
            for b in range(BASE)
        )
        for a in range(BASE)
    )


ADD_TABLE = build_add_table()


def add_digits_lookup(left: Sequence[int], right: Sequence[int]) -> tuple[int, ...]:
    """Equal-width big-endian S60 addition using a precomputed carry table."""
    validate_digits(left)
    validate_digits(right)
    if len(left) != len(right):
        raise ValueError("operands must have equal digit widths")
    out = [0] * len(left)
    carry = 0
    for i in range(len(left) - 1, -1, -1):
        out[i], carry = ADD_TABLE[left[i]][right[i]][carry]
    if carry:
        out.insert(0, carry)
    return tuple(out)


def add_digits_divmod(left: Sequence[int], right: Sequence[int]) -> tuple[int, ...]:
    """Equal-width reference addition using division and remainder."""
    validate_digits(left)
    validate_digits(right)
    if len(left) != len(right):
        raise ValueError("operands must have equal digit widths")
    out = [0] * len(left)
    carry = 0
    for i in range(len(left) - 1, -1, -1):
        total = left[i] + right[i] + carry
        carry, out[i] = divmod(total, BASE)
    if carry:
        out.insert(0, carry)
    return tuple(out)
