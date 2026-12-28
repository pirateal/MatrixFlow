# MatrixFlow Cache Compute Engine — first x86-64 / ARM64 validation

**Date:** 2026-12-29 (Australia/Sydney)  
**GitHub Actions run:** [52317101677](https://github.com/pirateal/MatrixFlow/actions/runs/52317101677)  
**Branch:** `matrixflow-three-architecture-lab`  
**Result:** all three jobs passed: x86-64 benchmark, ARM64 benchmark and cross-architecture checksum validation.

## What ran

Both standard free Ubuntu runner profiles ran the existing cache working-set diagnostic, existing exhaustive FP4 SIMD tests, existing three-representation native benchmark and the new MCCE workload.

MCCE performed the same three stages for every input byte:

1. Independent packed-FP4 lane addition `A + B -> SUM, CARRY1`.
2. XOR transform `SUM XOR C -> MIXED`.
3. Independent packed-FP4 lane addition `MIXED + D -> OUT, CARRY2`.

Each byte contains two FP4 lanes, so the two lane-add operations perform four logical FP4 lane additions per input byte. A scalar reference checked every output byte. A/B/C/D intermediate and final checksums matched on each runner, and the cross-architecture job verified that x86-64 and ARM64 produced identical logical outputs.

## Actual runner allocations

These are the guest-visible assignments from this particular run. They are not guaranteed hardware models for future jobs with the same runner labels.

| Property | Ubuntu x86-64 | Ubuntu ARM64 |
|---|---|---|
| Runner label | `ubuntu-latest` | `ubuntu-24.04-arm` |
| CPU | AMD EPYC 9V45 96-Core Processor | Arm Neoverse-N2 |
| Exposed CPUs | 4 logical / 2 cores | 4 CPUs / 4 cores |
| L1 data | 48 KiB per core (2 instances) | 64 KiB per core (4 instances) |
| L2 | 1 MiB per core (2 instances) | 1 MiB per core (4 instances) |
| Shared L3 | 32 MiB | 128 MiB |
| Runtime-selected FP4 backend | AVX-512 | SVE |

This allocation is materially different from earlier runner observations (including earlier Intel x86-64 and Neoverse-V3 assignments). That is why MatrixFlow must fingerprint every acquisition and must not associate a fixed cache size with a runner label.

## Cache tile plans

The initial tile budget is half the reported cache capacity divided by nine active data-array streams, rounded down to a 64-byte boundary.

| Per-array tile budget | x86-64 | ARM64 |
|---|---:|---:|
| L1 tile | 2,688 bytes | 3,584 bytes |
| L2 tile | 58,240 bytes | 58,240 bytes |
| L3 tile | 1,864,128 bytes | 7,456,512 bytes |

These are planning budgets, not cache reservations or a guarantee of residency.

## Timings

Median kernel time in milliseconds, three timed repetitions after warm-up. Lower is better. Initialization, checksum scans and scalar verification are excluded.

| Input bytes per array | x86 A baseline | x86 B blocked | x86 C fused | x86 D 4D lattice | ARM A baseline | ARM B blocked | ARM C fused | ARM D 4D lattice |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 KiB | 0.119 | 0.120 | 0.118 | 0.119 | 0.272 | 0.266 | 0.273 | 0.279 |
| 1 MiB | 0.480 | 0.568 | 0.477 | 0.475 | 1.114 | 1.082 | 1.094 | 1.119 |
| 4 MiB | 2.234 | 2.359 | 2.374 | 2.058 | 4.475 | 4.400 | 4.522 | 4.510 |
| 16 MiB | 10.120 | 10.539 | 9.892 | 8.007 | 18.224 | 18.815 | 19.242 | 18.120 |
| 64 MiB | 40.918 | 40.299 | 39.873 | 32.273 | 72.679 | 71.733 | 73.825 | 72.106 |

Relative to A on the same runner and same profile:

| Strategy | x86-64 at 64 MiB | ARM64 at 64 MiB |
|---|---:|---:|
| B — Cache blocked | 1.5% faster | 1.3% faster |
| C — Fused pipeline | 2.6% faster | 1.6% slower |
| D — 4D lattice | 26.8% faster | 0.8% faster |

### Initial interpretation

1. **D is promising on this x86 allocation.** It is close to baseline for 256 KiB and 1 MiB, 8.6% faster at 4 MiB, and about 26% faster at 16 MiB and 64 MiB. Its 32x32 cell-major layout lets the three-stage pipeline process one compact multidimensional cell at a time.
2. **D has no demonstrated material benefit on this ARM allocation yet.** Its timings stay within approximately 2.5% of baseline across all five profiles. That is too small to call a robust gain from one allocation.
3. **B is not automatically better.** Cache blocking is slower on the x86 1 MiB and 4 MiB profiles, and slower on several other profiles. The extra nested-loop and short-kernel-call overhead can outweigh the locality benefit.
4. **C fusion is modest on x86 and neutral-to-slightly-negative on ARM.** We should not assume that fusion is faster without considering the selected tile size, SIMD backend and CPU cache topology.
5. **Cache size alone did not predict the winner.** The x86 allocation had a smaller L3 than ARM but showed a substantial D-layout benefit. The runtime backend and the precise data-layout/access interaction matter.

## Correctness evidence

- Existing FP4 scalar, AVX2 and AVX-512 exhaustive tests passed on x86-64.
- Existing FP4 scalar, NEON and SVE exhaustive tests passed on ARM64.
- Existing three-representation native benchmark passed on both architectures.
- Existing cache working-set diagnostic passed on both architectures.
- New MCCE scalar-reference verification passed on every profile and every strategy.
- All five intermediate/final checksums matched between A, B, C and D on each worker.
- Cross-architecture checksum validation passed for every profile and strategy.

## Artifacts

- [Complete successful workflow run](https://github.com/pirateal/MatrixFlow/actions/runs/52317101677)
- [x86-64 worker artifact](https://github.com/pirateal/MatrixFlow/actions/runs/52317101677/artifacts/18060000690)
- [ARM64 worker artifact](https://github.com/pirateal/MatrixFlow/actions/runs/52317101677/artifacts/18059805768)
- [Cross-architecture summary](https://github.com/pirateal/MatrixFlow/actions/runs/52317101677/artifacts/18058402944)

## Next validation stage

Do not yet promote D as the universal MatrixFlow layout. Run a small repeatability stage:

1. Acquire three fresh x86-64 and three fresh ARM64 allocations, one allocation per short job.
2. Repeat the five-profile MCCE benchmark on each.
3. Randomise strategy execution order and retain three timed repeats per strategy.
4. Record the full cache topology, CPU fingerprint, selected SIMD backend and raw results for each allocation.
5. Compare the per-allocation D/A speedup distribution, not just the pooled average.
6. Only then add architecture/profile-specific scheduling preferences to the Hardware Resource Fabric.

The present run proves the experiment builds and the four strategies are functionally equivalent on both architectures. It provides an encouraging x86 result for the 4D lattice, but not yet enough repeatability evidence for a general scheduling rule.
