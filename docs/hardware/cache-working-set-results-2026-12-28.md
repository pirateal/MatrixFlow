# MatrixFlow cache working-set baseline — 2026-12-28

**Corrected benchmark run:** [GitHub Actions run 52216233139](https://github.com/pirateal/MatrixFlow/actions/runs/52216233139)  
**Result:** x86-64 and ARM64 benchmark jobs passed; cache JSON artifacts uploaded. The integration smoke job was also run in this workflow.

## Method

The C11 benchmark measured 13 working-set sizes from 4 KiB to 16 MiB. For each size it ran:

- 250,000 dependent index loads per repeat, reporting median nanoseconds per load.
- A sequential scan of 16 MiB per repeat, reporting median decimal GB/s.
- Three repeats per profile.

The pointer-chase array contains one 32-bit next-index per node. A nonlinear full-cycle permutation is constructed using reversible xor-left-shift operations and odd multipliers. The benchmark verifies that exactly one full traversal returns to its starting node before timing. The sequential scan uses that same array.

This is a warm/steady-state exploratory profile, not a cold-memory test. Working-set size describes the array allocation, not guaranteed residency in a specific cache. The process does not pin itself to a CPU and does not use privileged performance counters.

## Exact runner fingerprints

Both inventories were collected during the same workflow run as the benchmark, rather than inferred from runner labels.

| Attribute | Linux x86-64 | Linux ARM64 |
|---|---|---|
| Guest-visible CPU | Intel Xeon 6975P-C | Arm Neoverse-V3 |
| CPU allocation | 2 cores / 4 threads | 4 cores / 4 threads |
| Memory reported | about 16 GB | about 16 GB |
| OS image | Ubuntu 26.04.1 | Ubuntu 24.04.5 |
| L1 data cache | 48 KiB per core | 256 KiB per core |
| L1 instruction cache | 64 KiB per core | 256 KiB per core |
| L2 cache | 2 MiB per core | 12 MiB per core |
| L3 cache | 480 MiB shared, OS-reported | 96 MiB shared, OS-reported |
| Vector / matrix features | AVX2, FMA, AVX-512F/BW/VNNI | NEON, SVE, SVE2, I8MM, BF16 |
| Additional hardware feature | AMX-TILE, AMX-INT8, AMX-BF16 detected | — |

The Intel CPU feature detector also observed the AMX XSTATE bits, but deliberately reported AMX as **not usable by the current dispatcher**. Linux requires per-thread permission for AMX tile state; the permission request path has not yet been implemented. Do not execute AMX code yet.

These are guest-visible virtual-runner properties. Cache topology and CPU model can change between assignments even when the GitHub runner label is unchanged.

## Corrected measurements

| Working set | x86 pointer latency (ns/load) | ARM pointer latency (ns/load) | x86 sequential (GB/s) | ARM sequential (GB/s) |
|---:|---:|---:|---:|---:|
| 4 KiB | 1.628 | 1.471 | 28.816 | 14.532 |
| 8 KiB | 1.541 | 1.498 | 28.865 | 14.046 |
| 16 KiB | 1.541 | 1.471 | 28.835 | 13.776 |
| 32 KiB | 1.604 | 1.477 | 28.777 | 13.668 |
| 64 KiB | 3.130 | 1.476 | 28.918 | 13.622 |
| 128 KiB | 3.603 | 2.782 | 28.931 | 13.599 |
| 256 KiB | 3.858 | 3.856 | 28.968 | 13.587 |
| 512 KiB | 6.764 | 4.646 | 28.864 | 13.523 |
| 1 MiB | 11.882 | 9.305 | 29.257 | 13.489 |
| 2 MiB | 15.646 | 23.587 | 28.142 | 13.423 |
| 4 MiB | 16.006 | 32.232 | 28.847 | 13.506 |
| 8 MiB | 16.869 | 40.451 | 28.784 | 13.386 |
| 16 MiB | 23.823 | 53.923 | 25.256 | 12.936 |

## Initial observations

1. The ARM Neoverse-V3 runner reported much larger private L1 and L2 caches than the Intel Xeon guest. The latency curves show transitions at different working-set sizes, but cannot by themselves identify exact cache boundaries.
2. In this run, ARM had lower pointer-chase latency for the smallest sizes. At 2 MiB and above, the Intel guest was faster in this particular dependent-load test.
3. The Intel guest's sequential scan result was roughly twice the ARM guest's across much of this test. This is a guest-visible throughput result, not a measurement of DRAM-only bandwidth.
4. The measured values are sensitive to VM allocation, processor frequency, host contention, memory placement and scheduler migration. Repeat on multiple allocations before making a processor ranking.

## Important correction to the first pass

Run [52215873429](https://github.com/pirateal/MatrixFlow/actions/runs/52215873429) used an affine constant-stride permutation. That pattern was too predictable for the intended cache-latency experiment and is superseded. The benchmark was changed to a nonlinear full-cycle permutation, added a full-cycle integrity check, and was rerun as 52216233139. Use the measurements in this report, not the earlier affine-stride results, for future comparisons.

## Raw artifacts

- [Corrected x86-64 cache JSON](https://github.com/pirateal/MatrixFlow/actions/runs/52216233139/artifacts/18018601154)
- [Corrected ARM64 cache JSON](https://github.com/pirateal/MatrixFlow/actions/runs/52216233139/artifacts/18019050677)
- [x86-64 exact runner inventory](https://github.com/pirateal/MatrixFlow/actions/runs/52216233139/artifacts/18018811188)
- [ARM64 exact runner inventory](https://github.com/pirateal/MatrixFlow/actions/runs/52216233139/artifacts/18018402218)
- [x86-64 CPU feature report](https://github.com/pirateal/MatrixFlow/actions/runs/52216233139/artifacts/18019200403)
- [ARM64 CPU feature report](https://github.com/pirateal/MatrixFlow/actions/runs/52216233139/artifacts/18017424804)

## Next experiment

Keep the same controlled nonlinear pointer pattern, but compare MatrixFlow's FP4-packed, hex-matrix and multidimensional layouts with identical logical data and access sequences. Capture CPU affinity, cache topology and performance counters where permitted. Only after that should we test prefetching, SIMD or hardware-specific optimisations.
