# Pass 4 — Exhaustive 4-bit Algebra

## Core correction

A 4-bit value is a symbol in the range 0–15. It does not specify what arithmetic the hardware performs. The operator definitions determine the algebra. This experiment keeps three structures distinct:

1. **Z16** — integers modulo 16, with addition and multiplication reduced modulo 16. It is a ring, not a field; many nonzero values have no multiplicative inverse.
2. **GF(2)^4** — four independent Boolean bits, with component-wise XOR and AND. XOR is addition in the vector space; AND is a bitwise Boolean operation, not field multiplication across the packed nibble.
3. **GF(16)** — a true 16-element finite field represented as polynomials over GF(2), reduced modulo the irreducible polynomial x^4+x+1 (binary 0x13). Every nonzero element has a multiplicative inverse.

These are not IEEE FP4. FP4 is a floating-point encoding with sign/exponent/mantissa semantics that must be specified separately.

## Why MatrixFlow should care

The same 4-bit lattice node can support different hardware meanings depending on the selected operator plane. A MatrixFlow fabric could carry 4-bit symbols while selecting distinct operator layers for modular accumulation, bitwise logic, or finite-field transforms. The algebra cannot be silently switched mid-computation: each tensor/lattice region needs an explicit operator contract.

## Exhaustive validation

The module builds 16×16 lookup tables for Z16 addition, Z16 multiplication, bitwise XOR, bitwise AND and GF(16) multiplication. It validates identity behavior, the GF(16) nonzero inverses, and exhaustive associativity of GF(16) multiplication over all 16^3 triples.

Expected structural facts:

- Z16 has 8 multiplicative units (odd values), not 15.
- GF(16) has 15 nonzero elements and all 15 have multiplicative inverses.
- XOR is self-inverse: a XOR a = 0.
- Different operators produce different truth tables even though all inputs and outputs are 4-bit symbols.

## Run

```bash
python -m unittest discover -s experiments/computational_architecture -p "test_*.py" -v
python experiments/computational_architecture/four_bit_algebras.py --smoke
python experiments/computational_architecture/four_bit_algebras.py --print-tables
```

## Hardware follow-up

Implement each operator plane as a 4-bit truth-table or Boolean network, then compare LUT count, logic depth, switching activity and throughput on an FPGA. A table lookup is not automatically cheaper than a Boolean network; synthesis results are required.
