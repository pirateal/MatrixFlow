# MatrixFlow Cache Compute Engine — repeatability results, cohort 2

**Date:** 2026-12-29  
**GitHub Actions run:** [52318800092](https://github.com/pirateal/MatrixFlow/actions/runs/52318800092)  
**Branch:** `matrixflow-three-architecture-lab`  
**Result:** all six worker jobs and the aggregation job passed.

## Experiment

Three fresh standard Ubuntu x86-64 allocations and three fresh standard Ubuntu ARM64 allocations ran MCCE independently. Each job used a different deterministic order seed to shuffle strategies A/B/C per working-set profile; D was staged last to keep peak memory bounded. Each strategy used three timed repetitions after warm-up.

The experiment used the same packed-FP4 operation sequence and input values for all four strategies:

1. Independent FP4 lane addition: A + B -> SUM and CARRY1.
2. XOR transform: SUM XOR C -> MIXED.
3. Independent FP4 lane addition: MIXED + D -> OUT and CARRY2.

Every strategy was checked against the scalar reference. All intermediate and final checksums matched across all six allocations.

## Hardware actually acquired

| Architecture | Repeat | Guest-visible CPU | L1 data per instance | L2 per instance | Shared L3 | Selected backend |
|---|---:|---|---:|---:|---:|---|
| x86-64 | 1 | Intel Xeon 6975P-C | 48 KiB | 2 MiB | 480 MiB | AVX-512 |
| x86-64 | 2 | Intel Xeon 6975P-C | 48 KiB | 2 MiB | 480 MiB | AVX-512 |
| x86-64 | 3 | Intel Xeon 6975P-C | 48 KiB | 2 MiB | 480 MiB | AVX-512 |
| ARM64 | 1 | Arm Neoverse-N2 | 64 KiB | 1 MiB | 128 MiB | SVE |
| ARM64 | 2 | Arm Neoverse-N2 | 64 KiB | 1 MiB | 128 MiB | SVE |
| ARM64 | 3 | Arm Neoverse-N2 | 64 KiB | 1 MiB | 128 MiB | SVE |

These are guest-visible cache values. They do not imply exclusive ownership of the host's physical cache. The repeated assignments happened to expose the same CPU/cache profile within each architecture for this cohort; future runner acquisitions can differ.

## Strategy speedups

Speedup is baseline A time divided by the candidate strategy time. Values above 1.0 are faster. Values below 1.0 are slower. The median is calculated across the three independent runner allocations, each of which reports a median of three timed samples.

| Architecture | Input bytes per array | B / A | C / A | D / A | D / A range | D assessment |
|---|---:|---:|---:|---:|---:|---|
| x86-64 | 256 KiB | 0.948x | 1.021x | 1.071x | 0.993–1.137x | Mixed |
| x86-64 | 1 MiB | 0.995x | 1.047x | **1.145x** | 1.096–1.183x | Consistent positive |
| x86-64 | 4 MiB | 0.981x | 1.056x | **1.144x** | 1.057–1.151x | Consistent positive |
| x86-64 | 16 MiB | 1.041x | 1.020x | **1.177x** | 1.131–1.206x | Consistent positive |
| x86-64 | 64 MiB | 0.997x | 1.039x | **1.146x** | 1.144–1.154x | Consistent positive |
| ARM64 | 256 KiB | 1.016x | 1.005x | 0.973x | 0.971–0.978x | Not established |
| ARM64 | 1 MiB | 1.014x | 1.013x | 0.977x | 0.972–0.979x | Not established |
| ARM64 | 4 MiB | 1.024x | 0.998x | 0.990x | 0.986–0.991x | Not established |
| ARM64 | 16 MiB | 1.019x | 0.979x | 1.002x | 0.992–1.020x | Mixed |
| ARM64 | 64 MiB | 1.022x | 0.980x | 1.019x | 0.990–1.021x | Mixed |

## Findings

### 1. The 4D lattice layout has a repeatable x86-64 advantage for larger working sets

On the Xeon 6975P-C allocations, D was faster than baseline on all three allocations for every profile from 1 MiB through 64 MiB. The median improvements were approximately:

- 1 MiB: 14.5%.
- 4 MiB: 14.4%.
- 16 MiB: 17.7%.
- 64 MiB: 14.6%.

The 256 KiB profile was mixed, so there is no evidence that D should replace the baseline for small working sets.

### 2. The same 4D layout did not win on the tested Neoverse-N2 allocations

D was slower than baseline at 256 KiB, 1 MiB and 4 MiB. At 16 MiB and 64 MiB its median advantage was negligible or small, with allocation-to-allocation ranges crossing 1.0.

This is an important result: a layout that is beneficial on one CPU/cache profile should not automatically be selected for another architecture.

### 3. Cache blocking alone is not a universal improvement

B was generally close to baseline. Its gains on ARM were small (about 1–2.4%) and its x86 results were mixed. The extra nested loops and smaller kernel calls can offset locality benefits.

### 4. Fusion shows a different pattern from the lattice layout

C offered moderate improvements on x86 (about 2–5.6% across the profiles), but did not help the larger ARM profiles in this cohort. D combines temporal fusion with the 4D cell-major arrangement; the data-layout component appears particularly valuable on the tested x86 profile.

### 5. This is evidence for architecture-aware scheduling, not yet a universal rule

The six-run cohort is more controlled than a mixed hardware sample, but it is still a small sample on two guest-visible CPU families. We should repeat across different x86 and ARM cache profiles before generalising to every runner model.

## Suggested initial scheduler policy

Keep baseline A as the portable fallback.

For the exact measured Xeon 6975P-C / AVX-512 profile, prefer D for working sets of at least 1 MiB in this specific workload, subject to rechecking the fingerprint on every acquisition.

For the exact measured Neoverse-N2 / SVE profile, retain A as the default. Do not promote D until a different lattice cell/tile size demonstrates a repeatable improvement.

Do not key this decision on the runner label alone. Key it on the measured CPU model, cache topology, selected backend, working-set size and MCCE benchmark profile.

## Next experiment

Tune the multidimensional cell shape independently on the two architectures. Compare 8x8, 16x16, 32x32, 64x64 and 128x128 cells, plus rectangular shapes where appropriate, using the same operation sequence and cache-aware working-set sizes. This should identify whether ARM's result is a limitation of the current 32x32 cell size rather than the 4D layout concept itself.

## Artifacts

- [Successful six-allocation workflow](https://github.com/pirateal/MatrixFlow/actions/runs/52318800092)
- [Corrected repeatability summary artifact](https://github.com/pirateal/MatrixFlow/actions/runs/52318800092/artifacts/18060306982)
- [Original MCCE implementation and workflow](https://github.com/pirateal/MatrixFlow/tree/matrixflow-three-architecture-lab/experiments/cache_compute)
