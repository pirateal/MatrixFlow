# MatrixFlow packed-FP4 SIMD kernels

This module implements packed FP4 addition with runtime-selected CPU kernels.

## Data contract

Each byte stores one two-digit base-16 value: low nibble and high nibble. Addition propagates carry from the low digit into the high digit and truncates the final result to eight bits. This is a two-nibble representation of one 8-bit value, not two independent FP4 lanes. A separate lane-wise operator should add the two FP4 values independently and return each lane's carry flag separately.

## Backends

- Scalar C reference on every platform.
- x86 AVX2, compiled with a function-specific target attribute.
- x86 AVX-512F plus AVX-512BW, compiled with a function-specific target attribute.
- AArch64 NEON.

The runtime selector uses the MatrixFlow CPU feature detector and its usable-feature checks, not just a CPU name or compile-time target. AVX paths require OS-managed XSTATE. AMX is not used.

## Correctness

The test enumerates all 256 x 256 pairs of packed input bytes (65,536 combinations) for every backend exposed by the current runner. It then checks vector-boundary/tail lengths and deterministic random inputs. Every backend must match the scalar result byte-for-byte.

## Build and run

Compile with:

    cc -O3 -std=c11 -Wall -Wextra -Werror experiments/runner_probe/matrixflow_cpu_features.c experiments/simd/matrixflow_fp4_kernels.c experiments/simd/test_fp4_kernels.c -o test_fp4_kernels

Then run:

    ./test_fp4_kernels

Do not globally pass AVX2 or AVX-512 target flags. The ISA-specific functions have their own target attributes and are selected only after runtime checks, keeping the binary safe on older x86 CPUs.

## Scope

This is a packed-FP4 addition primitive, not yet a full MatrixFlow ALU or end-to-end accelerator. The next stage measures each backend over cache-resident and larger buffers, then integrates this primitive with the common three-architecture execution layer.


## Performance benchmark

After exhaustive correctness passes, the Linux architecture workflow measures every runtime-available backend over 4 KiB, 16 KiB, 64 KiB, 256 KiB, 1 MiB, 4 MiB and 16 MiB output buffers. In CI, each profile performs at least 32 MiB of output work per repeat and uses three timed repeats.

The scalar reference is compiled with loop vectorization disabled (GCC/Clang-specific function attributes) so the baseline is not silently transformed into a vector kernel by the compiler. Each working-set size is the size of one array; the total A+B+output footprint is three times that value. The report includes logical output GB/s and ns per output byte. These are arithmetic-kernel throughput figures, not DRAM bandwidth. The benchmark checksums all output buffers after timing and stores machine-readable JSON in a separate per-runner artifact.

The benchmark is intentionally run only after the exhaustive equality tests. Performance results are not accepted as valid for a backend that fails the scalar reference test.
