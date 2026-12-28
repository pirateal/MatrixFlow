# MatrixFlow independent-FP4-lane SIMD baseline — 2026-12-28

**GitHub Actions run:** [52218123437](https://github.com/pirateal/MatrixFlow/actions/runs/52218123437)  
**Workflow result:** success — x86-64 benchmark, ARM64 benchmark and integration smoke test all passed.

## Operator definition

Each byte contains two independent four-bit values:

- Lane 0 is bits 0–3.
- Lane 1 is bits 4–7.

For each lane, the kernel computes the four-bit sum modulo 16. There is no carry propagation between lanes. A separate carry-flags byte is written for each input byte:

- bit 0: carry from the low-nibble addition;
- bit 1: carry from the high-nibble addition;
- bits 2–7: always zero.

This operator is different from the base-16 two-digit addition benchmark, which propagates the low-nibble carry into the high nibble. Both operations are retained as separate MatrixFlow primitives because they represent different logic structures.

## Correctness

Every backend available on the assigned runner passed:

- all 65,536 possible input byte-pair combinations;
- 17 vector-boundary and tail lengths, including sizes immediately before and after SIMD widths;
- deterministic random data;
- separate byte-for-byte comparison of sum output and carry flags;
- validation that only carry flag bits 0 and 1 are used.

Run 52218123437 also passed the common three-architecture reference test and the integration smoke test.

## Actual runner hardware

The inventory was captured in the same workflow run as the benchmark. Runner labels are not treated as a guaranteed CPU model.

| Property | x86-64 | ARM64 |
|---|---|---|
| CPU | AMD EPYC 7763 | Arm Neoverse-N2 |
| Allocated CPU view | 2 cores / 4 threads | 4 cores / 4 threads |
| OS image | Ubuntu 26.04 | Ubuntu 24.04 |
| L1 data | 64 KiB across 2 instances | 256 KiB across 4 instances |
| L1 instruction | 64 KiB across 2 instances | 256 KiB across 4 instances |
| L2 | 1 MiB across 2 instances | 4 MiB across 4 instances |
| L3 | 32 MiB shared, OS-reported | 128 MiB shared, OS-reported |
| Features usable by process | AVX2, FMA | NEON, SVE, SVE2, I8MM, BF16 |
| Selected backend | AVX2 | NEON |

These are guest-visible virtual runner values. They do not prove dedicated bare-metal resources. The detector selects only features usable by the process; it does not dispatch SVE yet because an SVE kernel has not been implemented.

## Benchmark method

The benchmark uses portable C11 scalar reference code and the runtime-selected SIMD implementations. The scalar loop is explicitly kept from compiler auto-vectorisation on GCC/Clang. SIMD backends use AVX2, AVX-512F+BW (when present), or NEON. This run exposed AVX2 but not AVX-512 on the AMD runner, so AVX2 was selected. On the ARM runner, NEON was selected.

Seven per-array working-set sizes were tested: 4 KiB, 16 KiB, 64 KiB, 256 KiB, 1 MiB, 4 MiB and 16 MiB. Each timed repeat generated at least 32 MiB of packed sum output, with three timed repetitions. Each output byte represents **two** logical lane additions.

There are four arrays: A, B, sum and carry flags. The aggregate working-set footprint is four times the per-array size. For example, the 4 KiB profile has 16 KiB aggregate working set and the 16 MiB profile has 64 MiB aggregate working set.

The reported unit is billions of independent FP4 lane additions per second (decimal Gops/s). This is a logical arithmetic-operation rate, not memory bandwidth and not a count of machine instructions. It includes the cost of writing both sum and carry outputs.

## Results

Median lane additions per second (decimal billions of lane additions/s):

| Per-array size | x86 scalar | x86 AVX2 | ARM scalar | ARM NEON |
|---:|---:|---:|---:|---:|
| 4 KiB | 0.931 | 37.782 | 1.857 | 12.044 |
| 16 KiB | 0.934 | 37.010 | 1.858 | 12.058 |
| 64 KiB | 0.771 | 34.771 | 1.856 | 12.058 |
| 256 KiB | 0.771 | 25.885 | 1.840 | 11.770 |
| 1 MiB | 0.763 | 25.848 | 1.833 | 11.880 |
| 4 MiB | 0.822 | 13.133 | 1.829 | 11.481 |
| 16 MiB | 0.890 | 7.708 | 1.812 | 11.353 |

### Initial interpretation

1. The AVX2 path delivered about 40.6× the scalar lane-operation rate at 4 KiB per array on this AMD allocation. At 16 MiB per array it delivered about 8.7×.
2. NEON delivered about 6.5× the scalar lane-operation rate at 4 KiB per array and about 6.3× at 16 MiB.
3. The x86 profile drops as the four-array working set grows beyond the smallest profiles. The ARM profile is steadier through this tested range. This is consistent with different cache/memory behaviour, but the benchmark alone does not identify cache boundaries.
4. The comparison is not a controlled vendor benchmark: CPU models, allocated cores, cache topology, OS images and virtual host conditions differ.
5. This is a packed arithmetic primitive. It is not yet an end-to-end MatrixFlow ALU or a claim that a full general-purpose computer runs at these operation rates.

## Raw artifacts

- [Complete successful GitHub workflow](https://github.com/pirateal/MatrixFlow/actions/runs/52218123437)
- [x86 independent-lane performance JSON](https://github.com/pirateal/MatrixFlow/actions/runs/52218123437/artifacts/18019690362)
- [ARM independent-lane performance JSON](https://github.com/pirateal/MatrixFlow/actions/runs/52218123437/artifacts/18019301556)
- [x86 correctness report](https://github.com/pirateal/MatrixFlow/actions/runs/52218123437/artifacts/18017814105)
- [ARM correctness report](https://github.com/pirateal/MatrixFlow/actions/runs/52218123437/artifacts/18018154997)
- [x86 CPU and hardware feature report](https://github.com/pirateal/MatrixFlow/actions/runs/52218123437/artifacts/18019500720)
- [ARM CPU and hardware feature report](https://github.com/pirateal/MatrixFlow/actions/runs/52218123437/artifacts/18018897882)
- [x86 runner fingerprint](https://github.com/pirateal/MatrixFlow/actions/runs/52218123437/artifacts/18019770226)
- [ARM runner fingerprint](https://github.com/pirateal/MatrixFlow/actions/runs/52218123437/artifacts/18019715496)

## Next steps

1. Add an SVE implementation for the independent lane operation and validate it on Neoverse, while retaining NEON fallback.
2. Benchmark carry-only, sum-only and combined-output variants to isolate output-store overhead.
3. Integrate both base-16 and independent-lane operators into the FP4 computer representation and compare whole-operation sequences.
4. Develop corresponding primitive operators for the separate hex-matrix and multidimensional representations, using shared golden vectors.
5. Test heterogeneous dispatch and packet transfer only after each representation has matching correctness tests.
