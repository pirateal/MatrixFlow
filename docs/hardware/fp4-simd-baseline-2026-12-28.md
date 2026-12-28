# MatrixFlow packed-FP4 SIMD baseline — 2026-12-28

**CI run:** [52217514618](https://github.com/pirateal/MatrixFlow/actions/runs/52217514618)  
**Status:** all three workflow jobs passed, including x86-64, ARM64 and the integration smoke test.

## What the primitive computes

This experiment adds a base-16 two-digit packed adder. One byte stores a low hexadecimal digit and a high hexadecimal digit. The operation adds the low digits, propagates the low-digit carry into the high-digit addition, and truncates the final result to eight bits.

This is a two-nibble representation of one 8-bit value. It is **not** the same operation as adding two independent FP4 lanes in parallel. A separate lane-wise operator should return each 4-bit sum and each lane's carry flag independently. Keep these two semantics distinct when MatrixFlow expands the FP4 operator set.

## Correctness and dispatch

The scalar reference and every backend available on a runner were tested against all 256 × 256 possible pairs of packed input bytes (65,536 combinations). Each backend also passed 17 vector/tail lengths, including lengths immediately below and above the vector widths.

- AMD/Intel x86 runner: scalar, AVX2 and AVX-512F+BW passed on a processor exposing all three.
- ARM runner: scalar and NEON passed.
- All paths produced the same output checksums for each benchmark profile.

The runtime selector checks actual usable CPU features. The x86 kernels use function-specific AVX2 and AVX-512 target attributes; the binary is not globally compiled for those instruction sets. ARM selects NEON from Linux HWCAP detection. SVE/SVE2 are detected but no SVE implementation is included yet. AMX remains excluded from dispatch until per-thread OS permission is implemented.

## Exact guest-visible hardware in this run

| Property | x86-64 | ARM64 |
|---|---|---|
| CPU model | Intel Xeon Platinum 8370C | Arm Neoverse-N2 |
| Allocated CPUs | 2 cores / 4 threads | 4 cores / 4 threads |
| OS image | Ubuntu 26.04 | Ubuntu 24.04 |
| L1 data | 96 KiB total across 2 instances | 256 KiB total across 4 instances |
| L1 instruction | 64 KiB total across 2 instances | 256 KiB total across 4 instances |
| L2 | 2.5 MiB total across 2 instances | 4 MiB total across 4 instances |
| L3 | 48 MiB shared, OS-reported | 128 MiB shared, OS-reported |
| Runtime SIMD features used | AVX2 and AVX-512F/BW/VNNI usable | NEON usable |
| Selected backend | AVX-512 | NEON |

These are guest-visible values, not proof of dedicated bare-metal hardware. The operating system reported cache totals across the listed instances. A runner label can receive a different processor on a later allocation.

## Benchmark method

The benchmark compiled with C11 and -O3. The scalar reference loop has compiler-specific attributes that disable loop auto-vectorisation, so it remains a scalar baseline. ISA-specific functions are independently targeted and selected at runtime.

It measured seven per-array sizes: 4 KiB, 16 KiB, 64 KiB, 256 KiB, 1 MiB, 4 MiB and 16 MiB. Each profile processed at least 32 MiB of output bytes per timed repetition, with three repetitions. There are three arrays (input A, input B and output), so the aggregate A+B+output footprint is three times the per-array size. For example, the 16 MiB profile has a 48 MiB combined buffer footprint.

The reported rate is logical output bytes divided by elapsed time. It is an arithmetic-kernel throughput metric, not DRAM bandwidth. Small profiles are repeatedly processed from the same buffers, so their results reflect the cache-resident execution path. The benchmark is exploratory and does not pin CPU affinity or use privileged performance counters.

## Results

Median logical output throughput in decimal GB/s:

| Per-array size | x86 scalar | x86 AVX2 | x86 AVX-512 | ARM scalar | ARM NEON |
|---:|---:|---:|---:|---:|---:|
| 4 KiB | 0.681 | 21.851 | 30.105 | 1.163 | 7.581 |
| 16 KiB | 0.679 | 21.841 | 30.155 | 1.163 | 7.556 |
| 64 KiB | 0.680 | 21.459 | 29.731 | 1.162 | 7.557 |
| 256 KiB | 0.682 | 17.812 | 29.747 | 1.154 | 7.200 |
| 1 MiB | 0.679 | 9.450 | 9.531 | 1.149 | 7.434 |
| 4 MiB | 0.675 | 7.366 | 7.191 | 1.151 | 7.028 |
| 16 MiB | 0.671 | 4.443 | 4.547 | 1.149 | 6.561 |

### Observations

1. Runtime dispatch selected the best available implemented backend for each runner: AVX-512 on the Intel Xeon and NEON on the Neoverse-N2.
2. At 4 KiB per array, AVX-512 delivered about 44.2× the scalar loop's logical output throughput on this x86 allocation. At 16 MiB per array, it delivered about 6.8×.
3. On ARM, NEON delivered about 6.5× scalar throughput at 4 KiB per array and about 5.7× at 16 MiB.
4. On x86, AVX-512 was clearly faster than AVX2 for the smallest profiles. At 1 MiB and above, the two were much closer, suggesting that factors beyond vector width begin to dominate.
5. The ARM and x86 profiles have different CPU models, core counts and cache topologies. This is not a controlled CPU-vendor comparison. The result shows that the same MatrixFlow primitive compiles, passes exhaustive tests, and dispatches safely on both instruction-set families.

## Artifacts

- [Complete successful workflow](https://github.com/pirateal/MatrixFlow/actions/runs/52217514618)
- [x86 SIMD correctness report](https://github.com/pirateal/MatrixFlow/actions/runs/52217514618/artifacts/18017469262)
- [ARM SIMD correctness report](https://github.com/pirateal/MatrixFlow/actions/runs/52217514618/artifacts/18019041165)
- [x86 SIMD throughput report](https://github.com/pirateal/MatrixFlow/actions/runs/52217514618/artifacts/18018078131)
- [ARM SIMD throughput report](https://github.com/pirateal/MatrixFlow/actions/runs/52217514618/artifacts/18018812476)
- [x86 hardware fingerprint](https://github.com/pirateal/MatrixFlow/actions/runs/52217514618/artifacts/18017024977)
- [ARM hardware fingerprint](https://github.com/pirateal/MatrixFlow/actions/runs/52217514618/artifacts/18019725139)
- [x86 CPU feature report](https://github.com/pirateal/MatrixFlow/actions/runs/52217514618/artifacts/18018582015)
- [ARM CPU feature report](https://github.com/pirateal/MatrixFlow/actions/runs/52217514618/artifacts/18018418541)

## Next operator and architecture work

1. Implement an independent-lane FP4 adder that calculates the two nibble results separately and returns two lane carry flags without cross-nibble carry propagation.
2. Benchmark both arithmetic semantics using the same scalar/AVX2/AVX-512/NEON infrastructure.
3. Integrate the selected packed-FP4 operations into the three computer representations, then compare their memory layouts using identical logical work.
4. Add SVE/SVE2 kernels only after the NEON path and lane-wise semantics are stable.
