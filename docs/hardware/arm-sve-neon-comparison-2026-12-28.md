# MatrixFlow ARM NEON vs SVE comparison — 2026-12-28

**GitHub Actions run:** [52218987513](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513)  
**Result:** x86-64 job, ARM64 job and cross-architecture integration smoke test all passed.

## Hardware tested

The ARM runner was fingerprinted in the same run as the tests:

- CPU: Arm Neoverse-N2
- OS: Ubuntu 24.04
- Exposed allocation: 4 cores / 4 threads
- Cache query: 256 KiB L1 data across four instances; 256 KiB L1 instruction across four instances; 4 MiB L2 across four instances; 128 MiB shared L3 (OS-reported).
- Runtime feature detector: NEON, SVE, SVE2, I8MM and BF16 all available and usable by the process.

This is guest-visible VM hardware. Cache details are OS-reported and should not be interpreted as an exclusive bare-metal allocation.

## What changed

The Linux/AArch64 build now compiles the SVE functions as a separate SVE-targeted object using the ARM compiler target option -march=armv8.2-a+sve. The common dispatcher weak-links those functions and only registers them when the runtime detector reports SVE usable. This keeps non-SVE and non-ARM binaries portable.

The ARM backend list now exposes both NEON and SVE simultaneously:
- Scalar C reference.
- NEON intrinsics.
- SVE intrinsics.

SVE is appended last and remains the default when it is present, but both NEON and SVE are individually tested and benchmarked on the same CPU allocation. The x86 runtime list remains scalar plus whichever AVX2/AVX-512 implementations are usable.

## Correctness

On the Neoverse-N2 allocation, the following three backends passed:

- scalar;
- NEON;
- SVE.

For both base-16 carry-propagating addition and independent FP4 lane addition, each backend passed all 65,536 possible packed input-byte pairs, plus 17 vector-boundary/tail lengths and deterministic random inputs. Independent-lane results and carry flags matched the scalar reference byte-for-byte.

The x86-64 job also passed in the same workflow, and the cross-architecture integration smoke test passed.

## Independent FP4 lane addition: same-machine A/B

Median logical FP4 lane additions per second, decimal billions (Gops/s):

| Per-array size | Scalar | NEON | SVE |
|---:|---:|---:|---:|
| 4 KiB | 1.858 | 12.054 | 12.058 |
| 16 KiB | 1.858 | 12.047 | 12.050 |
| 64 KiB | 1.855 | 12.053 | 12.043 |
| 256 KiB | 1.840 | 11.663 | 11.732 |
| 1 MiB | 1.834 | 11.838 | 11.919 |
| 4 MiB | 1.815 | 11.344 | 11.680 |
| 16 MiB | 1.808 | 10.788 | 11.015 |

Four arrays participate: input A, input B, sum output and carry output. The total working set is four times the per-array size. Each output byte represents two logical FP4 lane additions; throughput includes writing sum and carry flags. These are kernel operation rates, not DRAM bandwidth.

## Base-16 carry-propagating addition: same-machine A/B

Median logical output bytes per second, decimal GB/s:

| Per-array size | Scalar | NEON | SVE |
|---:|---:|---:|---:|
| 4 KiB | 1.159 | 7.590 | 7.745 |
| 16 KiB | 1.163 | 7.627 | 7.736 |
| 64 KiB | 1.159 | 7.621 | 7.738 |
| 256 KiB | 1.155 | 7.367 | 7.465 |
| 1 MiB | 1.151 | 7.527 | 7.608 |
| 4 MiB | 1.152 | 7.384 | 7.401 |
| 16 MiB | 1.122 | 6.395 | 6.564 |

Three arrays participate: inputs A/B and output. The aggregate working set is three times the per-array size. These are logical output throughput figures, not memory bandwidth.

## Interpretation

1. SVE is genuinely executing: the correctness artifact selected SVE, and the performance reports enumerate scalar, NEON and SVE separately. The object is no longer merely compiled or feature-detected; its functions ran and produced matching results.
2. For the independent-lane operation, SVE and NEON are effectively tied on the smallest profiles. SVE is about 2–3% ahead on the 4–16 MiB profiles in this run.
3. For base-16 addition, SVE is about 1–3% ahead of NEON across these tested profiles.
4. The advantage is modest. This small byte-oriented kernel does not automatically turn SVE into a large speedup over NEON. The measured outcome depends on the kernel, generated code, vector length, compiler and CPU.
5. Do not generalise this result to all ARM processors. The current run reports an N2 runner, and other assignments may expose different Neoverse generations and vector configurations.

## Artifacts

- [Complete successful workflow](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513)
- [ARM exhaustive SIMD correctness report](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513/artifacts/18019741080)
- [ARM base-16 performance report (scalar/NEON/SVE)](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513/artifacts/18019970969)
- [ARM independent-lane performance report (scalar/NEON/SVE)](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513/artifacts/18019337209)
- [ARM runner hardware inventory](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513/artifacts/18020255460)
- [ARM runtime CPU feature report](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513/artifacts/18019841406)
- [x86 base-16 performance report](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513/artifacts/18020001005)
- [x86 independent-lane performance report](https://github.com/pirateal/MatrixFlow/actions/runs/52218987513/artifacts/18018968646)

## Next engineering step

Keep NEON and SVE as competing backends. Add SVE-vector-length reporting and an SVE2 experiment only where it has a concrete operator mapping. Then benchmark larger fused MatrixFlow logic sequences, because isolated nibble additions may not expose the benefits of vector-length scalability, lower-level data movement or multidimensional layouts.
