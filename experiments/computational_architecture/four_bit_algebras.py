"""Pass 4: exhaustive 4-bit algebra tables.

A 4-bit symbol is only a code. Different operator definitions create
different algebras: integers modulo 16 (Z16), four independent Boolean
bits (GF(2)^4), or the finite field GF(16). None is IEEE FP4 floating point.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

import numpy as np


MASK = 0xF
GF16_POLYNOMIAL = 0x13  # x^4 + x + 1


def _check_nibble(value: int) -> int:
    value = int(value)
    if not 0 <= value <= MASK:
        raise ValueError("4-bit symbol must be in [0, 15]")
    return value


def z16_add(a: int, b: int) -> int:
    return (_check_nibble(a) + _check_nibble(b)) & MASK


def z16_mul(a: int, b: int) -> int:
    return (_check_nibble(a) * _check_nibble(b)) & MASK


def bitwise_xor(a: int, b: int) -> int:
    return _check_nibble(a) ^ _check_nibble(b)


def bitwise_and(a: int, b: int) -> int:
    return _check_nibble(a) & _check_nibble(b)


def gf16_mul(a: int, b: int) -> int:
    """Polynomial-basis multiplication modulo x^4+x+1."""
    a, b = _check_nibble(a), _check_nibble(b)
    product = 0
    while b:
        if b & 1:
            product ^= a
        b >>= 1
        a <<= 1
        if a & 0x10:
            a ^= GF16_POLYNOMIAL
    return product & MASK


def build_tables() -> dict[str, np.ndarray]:
    tables = {
        "z16_add": np.zeros((16, 16), dtype=np.uint8),
        "z16_mul": np.zeros((16, 16), dtype=np.uint8),
        "xor": np.zeros((16, 16), dtype=np.uint8),
        "and": np.zeros((16, 16), dtype=np.uint8),
        "gf16_mul": np.zeros((16, 16), dtype=np.uint8),
    }
    for a in range(16):
        for b in range(16):
            tables["z16_add"][a, b] = z16_add(a, b)
            tables["z16_mul"][a, b] = z16_mul(a, b)
            tables["xor"][a, b] = bitwise_xor(a, b)
            tables["and"][a, b] = bitwise_and(a, b)
            tables["gf16_mul"][a, b] = gf16_mul(a, b)
    return tables


@dataclass(frozen=True)
class AlgebraReport:
    symbols: int
    table_entries_per_operator: int
    z16_add_identity: int
    z16_mul_identity: int
    gf16_mul_identity: int
    gf16_nonzero_inverses: int
    z16_nonzero_units: int
    xor_is_self_inverse: bool
    gf16_polynomial: str
    distinct_operator_pairs: int


def validate_algebras() -> AlgebraReport:
    t = build_tables()
    assert np.all(t["z16_add"][0] == np.arange(16))
    assert np.all(t["z16_mul"][1] == np.arange(16))
    assert np.all(t["gf16_mul"][1] == np.arange(16))
    assert np.array_equal(t["xor"], t["xor"].T)
    assert np.array_equal(t["gf16_mul"], t["gf16_mul"].T)

    inverses = sum(
        1 for a in range(1, 16)
        if any(gf16_mul(a, b) == 1 for b in range(1, 16))
    )
    z16_units = sum(1 for a in range(1, 16) if np.gcd(a, 16) == 1)

    # Exhaustive associativity for GF(16) multiplication.
    for a in range(16):
        for b in range(16):
            for c in range(16):
                if gf16_mul(gf16_mul(a, b), c) != gf16_mul(a, gf16_mul(b, c)):
                    raise AssertionError("GF(16) multiplication is not associative")

    distinct_pairs = sum(
        1 for a in range(16) for b in range(16)
        if len({
            int(t["z16_add"][a, b]),
            int(t["z16_mul"][a, b]),
            int(t["xor"][a, b]),
            int(t["and"][a, b]),
            int(t["gf16_mul"][a, b]),
        }) > 1
    )
    return AlgebraReport(
        symbols=16,
        table_entries_per_operator=256,
        z16_add_identity=0,
        z16_mul_identity=1,
        gf16_mul_identity=1,
        gf16_nonzero_inverses=inverses,
        z16_nonzero_units=z16_units,
        xor_is_self_inverse=bool(np.all(t["xor"][np.arange(16), np.arange(16)] == 0)),
        gf16_polynomial="x^4 + x + 1 (0x13)",
        distinct_operator_pairs=distinct_pairs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--print-tables", action="store_true")
    args = parser.parse_args()
    report = validate_algebras()
    print(json.dumps(asdict(report), indent=2))
    if args.print_tables:
        for name, table in build_tables().items():
            print(f"\n{name}\n{table.tolist()}")


if __name__ == "__main__":
    main()
