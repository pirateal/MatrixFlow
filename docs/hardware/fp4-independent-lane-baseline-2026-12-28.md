# MatrixFlow FP4 SIMD comparison — 2026-12-28

**GitHub Actions run:** [52218987513](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513)  
**Native benchmark jobs:** x86-64 and ARM64 both succeeded. The separate cross-architecture integration smoke test was still running when this report was prepared.

## Operator definitions

The benchmark measures two distinct packed-byte operations.

1. **Base-16 addition:** two nibbles form one two-digit base-16 value. Carry from the low nibble propagates into the high nibble.
2. **Independent FP4 lane addition:** each nibble is a separate four-bit value. The low and high nibble sums are independent; carry does not propagate between them. A separate output byte stores carry flags (bit 0 = low lane carry, bit 1 = high lane carry).

They are different arithmetic operators and must not be conflated.

## Same-runner hardware fingerprints

| Property | x86-64 runner | ARM64 runner |
|---|---|---|
| CPU model reported by guest | Intel Xeon Platinum 8573C | Arm Neoverse-N2 |
| Guest CPU allocation | 4 logical CPUs, 2 cores / 2 threads per core | 4 CPUs / 4 cores |
| OS image | Ubuntu latest | Ubuntu 24.04 ARM |
| L1 data | 96 KiB total (2 instances) | 256 KiB total (4 instances) |
| L1 instruction | 64 KiB total (2 instances) | 256 KiB total (4 instances) |
| L2 | 4 MiB total (2 instances) | 4 MiB total (4 instances) |
| L3 | 260 MiB reported | 128 MiB reported |
| Runtime-usable ISA | AVX2, AVX-512F/BW | NEON, SVE, SVE2 |
| Selected automatic backend | AVX-512 | SVE |

These are guest-visible virtual runner reports. Cache topology and CPU model are not guarantees of dedicated bare-metal hardware. The unusually large L3 values are OS-reported and should be cross-checked with working-set behaviour and hardware counters before drawing cache-capacity conclusions.

## Method

- Portable C11 scalar reference plus runtime-dispatched SIMD backends.
- Exhaustive tests over all 65,536 input-byte pairs for both operators, plus 17 tail/vector-boundary lengths and deterministic random buffers.
- Each backend is independently compared with scalar output; sum and carry arrays are checked byte-for-byte.
- Benchmark uses seven per-array working-set sizes: 4 KiB, 16 KiB, 64 KiB, 256 KiB, 1 MiB, 4 MiB and 16 MiB.
- Three timed repetitions; each repeat processes at least 32 MiB of packed output.
- Lane-add rate counts two FP4 additions per packed byte. It is a logical operation rate, not machine instruction throughput or DRAM bandwidth.
- Base-16 rate counts logical output bytes, not DRAM bandwidth.
- Lane benchmark working set includes four arrays: A, B, sum and carry flags. Base-16 includes A, B and output.
- Compare ISA backends within one runner. Do not interpret the x86-versus-ARM gap as a controlled architecture/vendor comparison.

## Independent FP4 lane addition

Median logical lane additions per second (decimal billions/s):

| Per-array working set | x86 scalar | x86 AVX2 | x86 AVX-512 | ARM scalar | ARM NEON | ARM SVE |
|---:|---:|---:|---:|---:|---:|---:|
| 4 KiB | 1.341 | 30.756 | 41.278 | 1.858 | 12.054 | 12.058 |
| 16 KiB | 1.319 | 24.589 | 39.368 | 1.858 | 12.047 | 12.050 |
| 64 KiB | 1.348 | 22.642 | 40.719 | 1.855 | 12.053 | 12.043 |
| 256 KiB | 1.320 | 22.358 | 38.779 | 1.840 | 11.663 | 11.732 |
| 1 MiB | 1.352 | 12.353 | 14.292 | 1.834 | 11.838 | 11.919 |
| 4 MiB | 1.341 | 12.385 | 14.425 | 1.815 | 11.344 | 11.680 |
| 16 MiB | 1.314 | 12.114 | 10.763 | 1.808 | 10.788 | 11.015 |

At the 4 KiB profile, AVX-512 is about 1.34× AVX2 on this x86 runner. At 16 MiB per array, AVX-512 falls below AVX2, indicating that the wider vector implementation is not automatically the best choice for every working-set regime.

On ARM, SVE and NEON are very close for this initial implementation: SVE is only marginally ahead at 4 KiB and about 2.1% ahead at 16 MiB. That difference is small enough to require more repetitions and noise controls before declaring a robust SVE advantage.

## Base-16 addition

Median logical output GB/s (decimal):

| Per-array working set | x86 scalar | x86 AVX2 | x86 AVX-512 | ARM scalar | ARM NEON | ARM SVE |
|---:|---:|---:|---:|---:|---:|---:|
| 4 KiB | 0.753 | 19.559 | 24.599 | 1.159 | 7.590 | 7.745 |
| 16 KiB | 0.753 | 18.853 | 24.527 | 1.163 | 7.627 | 7.736 |
| 64 KiB | 0.749 | 18.183 | 26.441 | 1.159 | 7.621 | 7.738 |
| 256 KiB | 0.758 | 18.512 | 26.891 | 1.155 | 7.367 | 7.465 |
| 1 MiB | 0.763 | 9.724 | 9.484 | 1.151 | 7.527 | 7.608 |
| 4 MiB | 0.778 | 9.803 | 9.590 | 1.152 | 7.384 | 7.401 |
| 16 MiB | 0.770 | 8.633 | 9.301 | 1.122 | 6.395 | 6.564 |

SVE is modestly ahead of NEON in this base-16 kernel. AVX-512 is ahead of AVX2 for smaller working sets but loses some of that advantage for larger ones. These are first-pass kernel measurements, not a final instruction-set tuning result.

## Correctness and interpretation

- The current workflow exhaustively tests scalar and every runtime-available SIMD backend on each host.
- x86 test run exercised scalar, AVX2 and AVX-512.
- ARM test run exercised scalar, NEON and SVE.
- Both arithmetic operators passed.
- Identical checksums across backends establish byte-identical results for the benchmark data.
- The performance figures are three-repeat medians. Shared virtual runners can vary in scheduling and frequency; small differences (particularly SVE vs NEON) are provisional.
- The results are packed arithmetic primitive rates, not full MatrixFlow computer performance or end-to-end application speed.

## Artifacts and workflow

- [Complete GitHub Actions run](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513)
- [x86 independent-lane report](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513/artifacts/18018968646)
- [ARM independent-lane report](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513/artifacts/18019337209)
- [x86 base-16 report](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513/artifacts/18018079063)
- [ARM base-16 report](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513/artifacts/18019970969)
- [x86 SIMD correctness report](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513/artifacts/18020105781)
- [ARM SIMD correctness report](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513/artifacts/18019741080)
- [x86 runner fingerprint](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513/artifacts/18018733422)
- [ARM runner fingerprint](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513/artifacts/18020255460)

## Next experiments

1. Increase timing repetitions and add warm-up / randomized backend order to reduce shared-runner noise.
2. Add an automatic working-set-aware dispatcher: compare per-backend performance by size, not just ISA width. Keep a safe scalar fallback.
3. Separate compute-only, output-store-only and combined kernels to identify store and cache effects.
4. Extend beyond add: FP4 compare, min/max, bitwise logic, saturating arithmetic, multiply lookup/table paths and carry/borrow variants.
5. Integrate these verified primitives into the FP4 computer's ALU and benchmark complete instruction sequences, not just a single operator.
6. Keep hex-matrix and multidimensional architectures independent; build equivalent operators and golden-vector tests before combining them.
