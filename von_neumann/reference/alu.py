"""8-bit ALU reference and MatrixFlow-oriented representations.

The module deliberately separates mathematical equivalence from performance:
- scalar: conventional integer reference;
- bit-plane: Boolean full-adder equations, one bit position at a time;
- fp4: two base-16 digits with an explicit inter-nibble carry/borrow.

All operations return architectural flags. These are software models, not claims
about physical gate count, clocklessness, speed, or power.
"""
from dataclasses import dataclass

MASK = 0xFF

@dataclass(frozen=True)
class ALUResult:
    value: int
    carry: bool
    zero: bool
    negative: bool
    overflow: bool


def _flags(a: int, b: int, value: int, carry: bool, subtract: bool) -> ALUResult:
    a &= MASK
    b &= MASK
    value &= MASK
    if subtract:
        overflow = bool(((a ^ b) & (a ^ value) & 0x80) != 0)
    else:
        overflow = bool((~(a ^ b) & (a ^ value) & 0x80) != 0)
    return ALUResult(value, bool(carry), value == 0, bool(value & 0x80), overflow)


def add_scalar(a: int, b: int, carry_in: int = 0) -> ALUResult:
    a &= MASK; b &= MASK; carry_in &= 1
    total = a + b + carry_in
    value = total & MASK
    # Signed overflow for A + B + carry-in is determined by the effective
    # two's-complement sum; the standard carry-in-aware sign test is used.
    signed_total = ((a ^ 0x80) - 0x80) + ((b ^ 0x80) - 0x80) + carry_in
    overflow = signed_total < -128 or signed_total > 127
    return ALUResult(value, total > MASK, value == 0, bool(value & 0x80), overflow)


def sub_scalar(a: int, b: int, borrow_in: int = 0) -> ALUResult:
    a &= MASK; b &= MASK; borrow_in &= 1
    subtrahend = b + borrow_in
    diff = a - subtrahend
    value = diff & MASK
    signed_total = ((a ^ 0x80) - 0x80) - ((b ^ 0x80) - 0x80) - borrow_in
    overflow = signed_total < -128 or signed_total > 127
    return ALUResult(value, a >= subtrahend, value == 0, bool(value & 0x80), overflow)


def add_bitplane(a: int, b: int, carry_in: int = 0) -> ALUResult:
    """Boolean bit-plane ripple equations; carry is explicit between planes."""
    a &= MASK; b &= MASK; carry = carry_in & 1
    value = 0
    carry_into_sign = 0
    for bit in range(8):
        av = (a >> bit) & 1
        bv = (b >> bit) & 1
        if bit == 7:
            carry_into_sign = carry
        propagate = av ^ bv
        sum_bit = propagate ^ carry
        carry = (av & bv) | (propagate & carry)
        value |= sum_bit << bit
    overflow = bool(carry_into_sign ^ carry)
    return ALUResult(value, bool(carry), value == 0, bool(value & 0x80), overflow)


def add_fp4(a: int, b: int, carry_in: int = 0) -> ALUResult:
    """Two FP4/base-16 digits; high digit receives low-digit carry."""
    a &= MASK; b &= MASK; carry_in &= 1
    lo = (a & 0x0F) + (b & 0x0F) + carry_in
    low_digit = lo & 0x0F
    nibble_carry = lo >> 4
    hi = (a >> 4) + (b >> 4) + nibble_carry
    value = ((hi & 0x0F) << 4) | low_digit
    carry_out = hi > 0x0F
    # Signed overflow remains a byte-level property, not a nibble property.
    signed_total = ((a ^ 0x80) - 0x80) + ((b ^ 0x80) - 0x80) + carry_in
    overflow = signed_total < -128 or signed_total > 127
    return ALUResult(value, carry_out, value == 0, bool(value & 0x80), overflow)


def sub_fp4(a: int, b: int, borrow_in: int = 0) -> ALUResult:
    """Two FP4/base-16 digits with explicit borrow propagation."""
    a &= MASK; b &= MASK; borrow_in &= 1
    lo_a, lo_b = a & 0x0F, b & 0x0F
    low_diff = lo_a - lo_b - borrow_in
    low_borrow = 1 if low_diff < 0 else 0
    low_digit = low_diff & 0x0F
    high_diff = (a >> 4) - (b >> 4) - low_borrow
    value = ((high_diff & 0x0F) << 4) | low_digit
    no_borrow = (a >= (b + borrow_in))
    signed_total = ((a ^ 0x80) - 0x80) - ((b ^ 0x80) - 0x80) - borrow_in
    overflow = signed_total < -128 or signed_total > 127
    return ALUResult(value, no_borrow, value == 0, bool(value & 0x80), overflow)


def xor_scalar(a: int, b: int) -> ALUResult:
    value = (a ^ b) & MASK
    return ALUResult(value, False, value == 0, bool(value & 0x80), False)
