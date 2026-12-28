# MatrixFlow packed-FP4 SIMD kernels

This module implements two packed-FP4 arithmetic operations with runtime-selected CPU kernels.

## Data contract

Each byte contains two 4-bit values: low nibble and high nibble.

1. Base-16 two-digit addition treats the packed byte as one two-digit hexadecimal value. Carry from the low digit propagates into the high digit. This is a packed 8-bit adder built from two 4-bit digit stages.
2. Independent-lane FP4 addition adds the low nibble and high nibble separately. Carry does not cross between lanes. The sum byte contains the two 4-bit results; a second byte per input element carries two overflow flags: bit 0 for the low lane, bit 1 for the high lane.

These are different mathematical operations, both useful for exploring MatrixFlow's packed logic organisation.

## Backends

- Scalar C reference on every platform.
- x86 AVX2, compiled with a function-specific target attribute.
- x86 AVX-512F plus AVX-512BW, compiled with a function-specific target attribute.
- AArch64 NEON.
- Linux/AArch64 SVE when the SVE object is built and the process reports SVE usable. On ARM, NEON and SVE are both exposed as separate backends when available so both can be tested and benchmarked on the same allocation; SVE is the default selected backend.

The runtime selector uses the MatrixFlow CPU feature detector and its usable-feature checks, not just a CPU name or compile-time target. AVX paths require OS-managed XSTATE. AMX is not used. The Linux ARM build compiles the SVE functions into a separate target-specific object and weak-links it; non-ARM/non-SVE builds retain their portable fallback.

## Correctness

The test enumerates all 256 × 256 pairs of packed input bytes (65,536 combinations) for both operations on every backend exposed by the current runner. It also checks vector-boundary/tail lengths and deterministic random inputs. For the lane-wise operation, the carry output is checked to use only bits 0 and 1. Every backend must match the scalar result byte-for-byte for both sums and carry flags.

## Build and run

Compile with:

    cc -O3 -std=c11 -Wall -Wextra -Werror -Iexperiments/runner_probe experiments/runner_probe/matrixflow_cpu_features.c experiments/simd/matrixflow_fp4_kernels.c experiments/simd/test_fp4_kernels.c -o test_fp4_kernels

Then run:

    ./test_fp4_kernels

Do not globally pass AVX2 or AVX-512 target flags. The ISA-specific functions have their own target attributes and are selected only after runtime checks, keeping the binary safe on older x86 CPUs.

## Performance

The two operators have separate throughput tests. The base-16 benchmark reports logical output GB/s. The independent-lane benchmark reports FP4 lane additions per second and accounts for four arrays (two inputs, sum output and carry flags). Both use 32 MiB of sum/output work per repeat, three timed repetitions and seven per-array working-set sizes.

## Scope

These are arithmetic primitives, not yet a full MatrixFlow ALU or end-to-end accelerator. The next stage benchmarks both operators over cache-resident and larger buffers, then integrates them with the common three-architecture execution layer.
