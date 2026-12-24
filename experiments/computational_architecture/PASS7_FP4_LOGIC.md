# Pass 7 — Packed FP4 Logic Kernel

## Definition used in this experiment

Here FP4 means a four-bit logical symbol with 16 possible states (0..15). It is not IEEE FP4 floating point and does not imply a floating-point exponent/mantissa encoding.

Two symbols are packed into one byte:
- low nibble = node 2k
- high nibble = node 2k+1

The kernel tests five operators over this alphabet:

1. XOR — componentwise bitwise logic.
2. AND — componentwise bitwise logic.
3. Z16 addition — integer addition modulo 16.
4. GF(16) multiplication — polynomial-basis finite-field multiplication modulo x^4+x+1 (0x13).
5. A reversible nonlinear 4-bit substitution — multiplicative inverse in GF(16), with zero fixed, followed by a fixed affine XOR transform.

These operations are distinct algebraic structures. In particular, Z16 arithmetic and GF(16) arithmetic are not interchangeable.

## Packed execution

The packed and byte-per-symbol kernels currently unpack each nibble, apply the same scalar operator, and repack. This establishes semantics and storage density, but it is not yet a vectorised packed-bit-sliced implementation. The benchmark intentionally measures whether the simple packed representation alone helps; it may be slower due to nibble extraction and insertion.

Storage is exactly 4 bits per node versus 8 bits in the byte reference (2× reduction). This does not guarantee 2× speed or energy reduction.

## Validation

The C++ program exhaustively checks all 16 states for field zero/one identities, all 256 operand pairs for output range and XOR/Z16 semantics, and verifies the nonlinear mapping is a permutation. The Python test compiles with C++17 and compares packed output against the byte reference over a deterministic 4096-node input.

## Benchmark

CI runs one million logical nodes and reports median times for each operator, plus observed packed-versus-byte speed ratio. Timings are specific to the GitHub CPU runner. A slower packed result is still useful: it tells us the next step must eliminate per-node nibble extraction, e.g. through bit-plane/SWAR logic or AVX2 lane operations.

## Next design step

Implement a bit-sliced representation with four bit planes (one plane per symbol bit). XOR/AND and selected Boolean networks can then operate on 64 or 256 symbols per machine instruction, without extracting each nibble. Keep arithmetic modulo 16 and GF(16) as separate functions, and compare all results against this scalar oracle.

This is the first low-level logic-kernel experiment, not yet a MatrixFlow neural inference kernel or proof of clockless computation.
