"""Carry-network candidates for composing small ALU cells.

The 4-bit group equations expose carry dependencies explicitly. They are
functional models; synthesis is required before comparing real gate depth/area.
"""
from dataclasses import dataclass

@dataclass(frozen=True)
class CarryGroup:
    propagate: int
    generate: int
    sum_value: int
    carry_out: int


def ripple_add4(a: int, b: int, carry_in: int = 0) -> CarryGroup:
    a &= 0xF; b &= 0xF; carry = carry_in & 1
    total = 0
    for bit in range(4):
        av = (a >> bit) & 1
        bv = (b >> bit) & 1
        p = av ^ bv
        s = p ^ carry
        carry = (av & bv) | (p & carry)
        total |= s << bit
    return CarryGroup(_group_propagate(a, b), _group_generate(a, b), total, carry)


def _group_propagate(a: int, b: int) -> int:
    # A group propagates an incoming carry iff every bit propagates it.
    p = (a ^ b) & 0xF
    return int(p == 0xF)


def _group_generate(a: int, b: int) -> int:
    # Carry-out with carry-in zero; equivalent to the expanded lookahead term.
    return int((a + b) > 0xF)


def lookahead_add4(a: int, b: int, carry_in: int = 0) -> CarryGroup:
    a &= 0xF; b &= 0xF; cin = carry_in & 1
    p = [(a >> i & 1) ^ (b >> i & 1) for i in range(4)]
    g = [(a >> i & 1) & (b >> i & 1) for i in range(4)]
    c = [cin]
    # Expanded carry-lookahead equations. No serial carry loop is used here.
    c1 = g[0] | (p[0] & c[0])
    c2 = g[1] | (p[1] & g[0]) | (p[1] & p[0] & c[0])
    c3 = (g[2] | (p[2] & g[1]) | (p[2] & p[1] & g[0]) |
          (p[2] & p[1] & p[0] & c[0]))
    c4 = (g[3] | (p[3] & g[2]) | (p[3] & p[2] & g[1]) |
          (p[3] & p[2] & p[1] & g[0]) |
          (p[3] & p[2] & p[1] & p[0] & c[0]))
    carries = [c1, c2, c3, c4]
    value = 0
    for i in range(4):
        value |= (p[i] ^ (cin if i == 0 else carries[i - 1])) << i
    return CarryGroup(int(all(p)), int(c4 if cin == 0 else (c4)), value, c4)


def add8_two_groups(a: int, b: int, carry_in: int = 0) -> tuple[int, int]:
    """Compose two 4-bit groups; return (8-bit sum, carry-out)."""
    a &= 0xFF; b &= 0xFF; cin = carry_in & 1
    low = lookahead_add4(a & 0xF, b & 0xF, cin)
    high = lookahead_add4(a >> 4, b >> 4, low.carry_out)
    return ((high.sum_value << 4) | low.sum_value, high.carry_out)
