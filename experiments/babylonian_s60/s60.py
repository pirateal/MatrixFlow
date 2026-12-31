"""Exact arithmetic primitives for Old Babylonian-style base-60 numbers."""
from __future__ import annotations
from dataclasses import dataclass
from fractions import Fraction
from math import gcd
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

def subtract_digits(left: Sequence[int], right: Sequence[int]) -> tuple[int, ...]:
    a, b = decode_integer(left), decode_integer(right)
    if a < b:
        raise ValueError("negative result is outside the unsigned digit operation")
    return encode_integer(a - b)

def multiply_digits(left: Sequence[int], right: Sequence[int]) -> tuple[int, ...]:
    return encode_integer(decode_integer(left) * decode_integer(right))

@dataclass(frozen=True)
class S60Number:
    """Exact signed value: coefficient / 60**scale."""
    coefficient: int
    scale: int = 0
    def __post_init__(self):
        if not isinstance(self.coefficient, int):
            raise TypeError("coefficient must be an integer")
        if not isinstance(self.scale, int) or self.scale < 0:
            raise ValueError("scale must be a non-negative integer")
    @property
    def fraction(self) -> Fraction:
        return Fraction(self.coefficient, BASE ** self.scale)
    def normalized(self) -> "S60Number":
        c, s = self.coefficient, self.scale
        while s and c % BASE == 0:
            c //= BASE
            s -= 1
        return S60Number(c, s)
    def __add__(self, other: "S60Number") -> "S60Number":
        s = max(self.scale, other.scale)
        a = self.coefficient * BASE ** (s - self.scale)
        b = other.coefficient * BASE ** (s - other.scale)
        return S60Number(a + b, s).normalized()
    def __sub__(self, other: "S60Number") -> "S60Number":
        s = max(self.scale, other.scale)
        a = self.coefficient * BASE ** (s - self.scale)
        b = other.coefficient * BASE ** (s - other.scale)
        return S60Number(a - b, s).normalized()
    def __mul__(self, other: "S60Number") -> "S60Number":
        return S60Number(self.coefficient * other.coefficient,
                         self.scale + other.scale).normalized()
    def to_digits(self) -> tuple[int, ...]:
        return encode_integer(abs(self.coefficient))

def divide_to_precision(numerator: S60Number, denominator: S60Number,
                        fractional_places: int) -> S60Number:
    if denominator.coefficient == 0:
        raise ZeroDivisionError("sexagesimal division by zero")
    if fractional_places < 0:
        raise ValueError("fractional_places must be non-negative")
    q = numerator.fraction / denominator.fraction
    scaled = q * BASE ** fractional_places
    return S60Number(scaled.numerator // scaled.denominator,
                     fractional_places).normalized()

def regular_reciprocal(denominator: int) -> S60Number | None:
    """Exact reciprocal iff the reduced denominator has only 2,3,5 factors."""
    if not isinstance(denominator, int) or denominator <= 0:
        raise ValueError("denominator must be a positive integer")
    reduced = denominator // gcd(denominator, 1)
    for p in (2, 3, 5):
        while reduced % p == 0:
            reduced //= p
    if reduced != 1:
        return None
    value, scale = Fraction(1, denominator), 0
    while value.denominator != 1:
        value *= BASE
        scale += 1
    return S60Number(value.numerator, scale).normalized()

def encode_fp4_digit(digit: int) -> tuple[int, int]:
    _check_digit(digit)
    return digit >> 4, digit & 15

def decode_fp4_digit(high: int, low: int) -> int:
    if not (isinstance(high, int) and 0 <= high <= 15):
        raise ValueError("high nibble must be in 0..15")
    if not (isinstance(low, int) and 0 <= low <= 15):
        raise ValueError("low nibble must be in 0..15")
    digit = (high << 4) | low
    _check_digit(digit)
    return digit

def matrix_multiply(left: Sequence[Sequence[S60Number]],
                    right: Sequence[Sequence[S60Number]]) -> list[list[S60Number]]:
    if not left or not right or not left[0] or not right[0]:
        raise ValueError("matrices must be non-empty")
    inner = len(left[0])
    if any(len(row) != inner for row in left):
        raise ValueError("left matrix is ragged")
    if any(len(row) != len(right[0]) for row in right):
        raise ValueError("right matrix is ragged")
    if len(right) != inner:
        raise ValueError("matrix dimensions do not conform")
    result = []
    for row in left:
        out = []
        for col in zip(*right):
            total = S60Number(0)
            for a, b in zip(row, col):
                total = total + a * b
            out.append(total)
        result.append(out)
    return result
