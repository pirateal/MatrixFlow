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

## First GitHub CPU result and correction

The initial 1,048,576-node run passed exact packed-vs-byte comparisons and confirmed a 2× storage reduction. However, the first packed implementation was slower for most operators:

| Operator | Byte reference (ms) | Initial packed (ms) | Packed/reference |
|---|---:|---:|---:|
| XOR | 0.403 | 1.010 | 0.40× |
| AND | 0.390 | 1.002 | 0.39× |
| Z16 add | 0.445 | 1.040 | 0.43× |
| GF16 multiply | 2.507 | 3.134 | 0.80× |
| GF16 inverse-affine S-box | 16.425 | 18.241 | 0.90× |

The first version extracted and inserted each nibble separately. That erased the storage advantage in execution time. This is a valuable negative result: compact storage by itself is not a fast kernel.

The implementation has now been revised:
- XOR and AND operate directly on packed bytes (two independent 4-bit lanes at once).
- Z16 addition explicitly masks each nibble so carries cannot cross lanes.
- GF16 multiplication and the nonlinear S-box use precomputed 16-state lookup tables.

The optimized implementation is queued for a fresh benchmark. Do not treat the initial timings as the performance of the revised kernel.

## Optimised packed-kernel result

After replacing per-nibble bitwise work with direct packed-byte operations and using lookup tables for GF16/S-box logic, the 1,048,576-node GitHub CPU benchmark passed exact comparisons:

| Operator | Byte reference (ms) | Optimised packed (ms) | Measured ratio |
|---|---:|---:|---:|
| XOR | 0.779 | 0.283 | 2.75× |
| AND | 0.765 | 0.278 | 2.75× |
| Z16 add | 0.760 | 0.449 | 1.69× |
| GF16 multiply | 2.231 | 1.158 | 1.93× |
| GF16 inverse-affine S-box | 19.821 | 0.841 | 23.56× |

The packed buffer was 524,288 bytes versus 1,048,576 bytes for the byte-per-node reference: exactly 2× smaller. The large S-box ratio is primarily a comparison between an intentionally simple arithmetic inverse-search reference and a precomputed lookup table; it must not be presented as a pure FP4 bit-packing speedup.

Workflow: https://github.com/pirateal/MatrixFlow/actions/runs/51548736660

These are single-runner median timings for this implementation, not portable guarantees. They demonstrate that packed FP4 can be faster when operations are performed directly on packed lanes or through appropriate tables. The result motivates the next stage: bit-sliced/SWAR logic, multi-operation fusion, and cache-resident lattice updates.

## Next design step

Implement a bit-sliced representation with four bit planes (one plane per symbol bit). XOR/AND and selected Boolean networks can then operate on 64 or 256 symbols per machine instruction, without extracting each nibble. Keep arithmetic modulo 16 and GF(16) as separate functions, and compare all results against this scalar oracle.

This is the first low-level logic-kernel experiment, not yet a MatrixFlow neural inference kernel or proof of clockless computation.
