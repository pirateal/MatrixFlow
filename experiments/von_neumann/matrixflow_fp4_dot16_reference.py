"""Bit-accurate E2M1 FP4 dot-product reference for MatrixFlow RTL.

E2M1 values are represented internally as signed integer q in half-units:
value = q / 2. Sixteen encodings are finite; signed zero decodes to zero.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import random


E2M1_MAGNITUDES: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 8, 12)


@dataclass(frozen=True)
class DotResult:
    accum_q2: int
    fp4_result: int
    overflow: bool
    inexact: bool
    underflow: bool

    @property
    def flags(self) -> int:
        return (int(self.overflow) << 2) | (int(self.inexact) << 1) | int(self.underflow)


def decode_e2m1(code: int) -> int:
    """Decode one 4-bit E2M1 code to a signed integer in half-units."""
    if not 0 <= code < 16:
        raise ValueError("E2M1 code must be a four-bit integer")
    sign = -1 if code & 0x8 else 1
    exponent = (code >> 1) & 0x3
    fraction = code & 0x1
    if exponent == 0:
        magnitude = fraction
    else:
        magnitude = (2 + fraction) << (exponent - 1)
    return sign * magnitude


def encode_e2m1(magnitude_q: int, negative: bool = False) -> int:
    """Encode an exactly representable half-unit magnitude; zero is canonical."""
    encodings = {
        0: 0x0,
        1: 0x1,
        2: 0x2,
        3: 0x3,
        4: 0x4,
        6: 0x5,
        8: 0x6,
        12: 0x7,
    }
    try:
        positive = encodings[magnitude_q]
    except KeyError as exc:
        raise ValueError("magnitude is not representable in E2M1") from exc
    if magnitude_q == 0:
        return 0
    return positive | (0x8 if negative else 0)


def round_accumulator_q2(accum_q2: int) -> tuple[int, bool, bool, bool]:
    """Round quarter-unit dot accumulation to E2M1 using nearest, ties-even.

    accum_q2 represents a real-valued dot product as accum_q2 / 4.
    The output FP4 magnitude q represents q / 2, so rounding compares
    abs(accum_q2) against 2*q. Overflow saturates to maximum finite 6.
    """
    magnitude = abs(accum_q2)
    distances = [abs(magnitude - 2 * candidate) for candidate in E2M1_MAGNITUDES]
    # Even candidate indices correspond to even E2M1 significands
    # (zero, 2, 2, 2 in the successive normal exponent bands).
    best_index = min(range(len(distances)), key=lambda index: (distances[index], index & 1))
    best_q = E2M1_MAGNITUDES[best_index]
    result = encode_e2m1(best_q, negative=accum_q2 < 0)
    overflow = magnitude > 24
    inexact = distances[best_index] != 0
    underflow = magnitude != 0 and best_q == 0
    return result, overflow, inexact, underflow


def dot16(activations: tuple[int, ...], weights: tuple[int, ...]) -> DotResult:
    """Compute a 16-lane exact-product dot and round once to E2M1."""
    if len(activations) != 16 or len(weights) != 16:
        raise ValueError("dot16 requires exactly 16 activations and 16 weights")
    accumulator = sum(decode_e2m1(a) * decode_e2m1(w) for a, w in zip(activations, weights))
    result, overflow, inexact, underflow = round_accumulator_q2(accumulator)
    return DotResult(accumulator, result, overflow, inexact, underflow)


def pack_lanes(codes: tuple[int, ...]) -> int:
    if len(codes) != 16:
        raise ValueError("exactly 16 E2M1 codes are required")
    packed = 0
    for lane, code in enumerate(codes):
        if not 0 <= code < 16:
            raise ValueError("lane code must be a four-bit integer")
        packed |= code << (4 * lane)
    return packed


def generate_test_vectors(random_cases: int = 2048, seed: int = 20261225):
    """Yield exhaustive single-lane products, full-lane patterns and random cases."""
    zero = (0,) * 16

    # Every encoding pair is exercised independently in every lane position:
    # 16*16 pairs * 16 lane positions = 4096 cases.
    for lane, (a_code, w_code) in product(range(16), product(range(16), repeat=2)):
        activations = [0] * 16
        weights = [0] * 16
        activations[lane] = a_code
        weights[lane] = w_code
        yield tuple(activations), tuple(weights)

    # All lanes equal: checks exact accumulation and saturation across the full tile.
    for a_code, w_code in product(range(16), repeat=2):
        yield (a_code,) * 16, (w_code,) * 16

    # Alternating signs and mixed magnitudes exercise cancellation and rounding.
    patterns = [
        (tuple([0x7, 0xF] * 8), tuple([0x7] * 16)),
        (tuple([0x7] * 16), tuple([0x7, 0xF] * 8)),
        (tuple([0x1] * 16), tuple([0x1] * 16)),
        (tuple([0x9] * 16), tuple([0x1] * 16)),
        (tuple([0x8, 0x0] * 8), tuple([0x7] * 16)),
        (tuple([0x6, 0x7] * 8), tuple([0x6, 0x7] * 8)),
        (zero, tuple([0x7] * 16)),
        (tuple([0x8] * 16), tuple([0x7] * 16)),
    ]
    yield from patterns

    rng = random.Random(seed)
    for _ in range(random_cases):
        activations = tuple(rng.randrange(16) for _ in range(16))
        weights = tuple(rng.randrange(16) for _ in range(16))
        yield activations, weights
