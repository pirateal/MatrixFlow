"""Six-plane S60 arithmetic bridge for MatrixFlow FP4/bit-sliced logic.

A 64-bit word represents one bit position across 64 independent S60 digits.
The two FP4 nibbles are a storage/logic grouping; only six of their eight
bits are used by a valid S60 digit (0..59).
"""
from __future__ import annotations

BASE = 60
LANES = 64
MASK = (1 << LANES) - 1


def transpose_to_planes(digits: list[int] | tuple[int, ...]) -> tuple[int, ...]:
    if len(digits) != LANES:
        raise ValueError(f"exactly {LANES} lanes required")
    planes = [0] * 6
    for lane, digit in enumerate(digits):
        if not isinstance(digit, int) or not 0 <= digit < BASE:
            raise ValueError("S60 digit outside 0..59")
        bit = 1 << lane
        for p in range(6):
            if (digit >> p) & 1:
                planes[p] |= bit
    return tuple(planes)


def transpose_from_planes(planes: tuple[int, ...] | list[int]) -> tuple[int, ...]:
    if len(planes) != 6 or any(not isinstance(p, int) or p & ~MASK for p in planes):
        raise ValueError("six 64-bit planes required")
    out = [0] * LANES
    for p, plane in enumerate(planes):
        for lane in range(LANES):
            out[lane] |= ((plane >> lane) & 1) << p
    if any(d >= BASE for d in out):
        raise ValueError("plane representation contains reserved S60 code 60..63")
    return tuple(out)


def _add_constant_7(value: list[int], constant: int) -> list[int]:
    carry = 0
    out = []
    for bit in range(7):
        a = value[bit]
        b = MASK if (constant >> bit) & 1 else 0
        out.append(a ^ b ^ carry)
        carry = (a & b) | (a & carry) | (b & carry)
    return out


def add_planes(left: tuple[int, ...], right: tuple[int, ...],
               carry_in: int = 0) -> tuple[tuple[int, ...], int]:
    """Add 64 pairs in parallel; return six result planes and carry mask."""
    if len(left) != 6 or len(right) != 6:
        raise ValueError("six input planes required")
    if any((p | q) & ~MASK for p, q in zip(left, right)):
        raise ValueError("plane exceeds 64 lanes")
    if not isinstance(carry_in, int) or carry_in & ~MASK:
        raise ValueError("carry_in must be a 64-bit lane mask")
    carry = carry_in
    raw = []
    for bit in range(6):
        a, b = left[bit], right[bit]
        propagate = a ^ b
        raw.append(propagate ^ carry)
        carry = (a & b) | (propagate & carry)
    raw.append(carry)

    # A 7-bit binary sum is in 0..119. For values >=60, subtract 60
    # in parallel; the threshold mask is the outgoing base-60 carry.
    overflow = raw[6] | (raw[5] & raw[4] & (raw[3] | raw[2]))
    corrected = _add_constant_7(raw, 68)  # 128 - 60, modulo 128
    result = tuple((raw[p] & ~overflow) | (corrected[p] & overflow)
                   for p in range(6))
    return result, overflow


def add_batch(left: list[int] | tuple[int, ...],
              right: list[int] | tuple[int, ...],
              carry_in: list[int] | tuple[int, ...] | None = None
              ) -> tuple[tuple[int, ...], tuple[int, ...]]:
    if len(left) != LANES or len(right) != LANES:
        raise ValueError(f"exactly {LANES} lanes required")
    carries = tuple(carry_in or (0,) * LANES)
    if len(carries) != LANES or any(c not in (0, 1) for c in carries):
        raise ValueError("carry_in must contain 64 binary values")
    lp, rp = transpose_to_planes(left), transpose_to_planes(right)
    cmask = sum(c << i for i, c in enumerate(carries))
    result_planes, carry_mask = add_planes(lp, rp, cmask)
    result = transpose_from_planes(result_planes)
    carry_out = tuple((carry_mask >> i) & 1 for i in range(LANES))
    return result, carry_out
