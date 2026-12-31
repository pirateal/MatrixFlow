# MatrixFlow Conventional AVX2 ALU Baseline

This experiment adds an independent conventional packed-byte implementation of the same four 4-bit ALU operations used by the ICRB: ADD mod 16 (with carry), XOR, AND and OR.

## Implementation

- One byte stores one logical 4-bit operand or opcode.
- The AVX2 kernel evaluates 32 independent lanes per vector using byte-wise add, Boolean operations and opcode masks.
- A scalar implementation is compiled with GCC's loop vectorization disabled, so it remains a scalar reference.
- Inputs are generated once and reused. Both paths operate on the same arrays; output and carry arrays are checked byte-for-byte.
- Timings use five repetitions and report the median for 1, 4, 16 and 32 MiB total working sets (three read arrays plus two write arrays).

## Why this comparison matters

The ICRB bit-sliced circuit is compared against a lane-by-lane scalar implementation. That is useful for validating the representation, but it is not a strong performance baseline. This AVX2 path provides a conventional CPU SIMD reference for the same ALU truth table. It is deliberately a separate measurement: its packed-byte representation has a different memory footprint and data layout from the 128-byte ICRB CircuitWord.

Do not compare the AVX2 rates to ICRB rates as if they were a fully normalized end-to-end workload. The next step is to add a common-input/common-output harness or convert the conventional representation into the bit-plane layout outside the timed region, then compare execution cost and conversion cost separately.

## Portability and interpretation

The workflow compiles this baseline with -mavx2 on Ubuntu x86-64 candidates. It does not run on ARM64. AVX2 availability is expected on the acquired x86 runners; if the host lacks AVX2, the executable will fail and the job will expose that incompatibility rather than silently fall back.

This benchmark tests a conventional CPU SIMD implementation, not physical hardware replication. It is a fairer baseline than the scalar loop, but it is not yet a complete performance verdict on MatrixFlow.
