"""Independent unsigned base-60 positional integer addition kernel.

Semantics recovered from the pinned MatrixFlow Babylonian S60 implementation.
This is a modern exact arithmetic implementation, not a claim about ancient
electronic hardware or a full signed/fixed-point number format.
"""
from __future__ import annotations

from typing import Sequence

BASE = 60


def _check_digit(digit: int) -> None:
    if not isinstance(digit, int) or not 0 <= digit < BASE:
        raise ValueError(f"sexagesimal digit must be an integer in 0..59: {digit!r}")


def encode_integer(value: int) -> tuple[int, ...]:
    if not isinstance(value, int) or value < 0:
        raise ValueError("value must be a non-negative integer")
    if value == 0:
        return (0,)
    out = []
    while value:
        value, digit = divmod(value, BASE)
        out.append(digit)
    return tuple(reversed(out))


def decode_integer(digits: Sequence[int]) -> int:
    if not digits:
        raise ValueError("at least one digit is required")
    value = 0
    for digit in digits:
        _check_digit(digit)
        value = value * BASE + digit
    return value


def add_digits(left: Sequence[int], right: Sequence[int]) -> tuple[int, ...]:
    return encode_integer(decode_integer(left) + decode_integer(right))
