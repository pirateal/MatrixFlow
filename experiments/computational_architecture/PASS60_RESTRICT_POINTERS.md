# Pass60 — Restrict-Pointer Alias Analysis

## Objective

Pass60 tests whether an explicit non-aliasing contract helps the compiler optimise the weighted 4D FP4 state, input, current and next arrays.

The direct baseline uses the Pass54 pointer kernel. The candidate is the same loop body with compiler-specific restrict qualifiers on all four pointer parameters:
- MSVC: __restrict
- GCC/Clang: __restrict__

The benchmark allocates state, input, buffer0 and buffer1 separately, so the non-aliasing promise is valid for every tested call. Both standard vector storage and 64-byte-aligned storage are tested.

## Build correction

The first Pass60 attempt exposed a nested translation-unit entry-point macro problem because it included the entire Pass54 benchmark source. That draft was discarded. The corrected source includes only the common mesh reference, and carries the Pass54 baseline kernel and aligned allocator into the standalone translation unit. The corrected run is the only one used for the results below.

## Exactness and CI

- Each direct and restrict-qualified variant is compared byte-for-byte against the preferred serial Pass47/ANF output before timing is accepted.
- Side-2 also checks against the independent decoded scalar byte oracle.
- The compiler-specific restrict spellings build on both platforms.
- Both GCC/Linux and MSVC/Windows compilation, exactness and full six-size sweeps passed in [Pass60 workflow run #3](https://github.com/pirateal/MatrixFlow/actions/runs/51709341963).
- All 24 benchmark records report exact_match=true and retain the 120-byte coefficient table.

## Method

Each case performs four recurrence iterations and seven timed repeats, reports medians, and rotates the order across standard direct, standard restrict, aligned direct and aligned restrict variants. Sides are 8, 12, 16, 20, 22 and 24.

Gain is standard-direct time divided by candidate time; values above 1 are faster.

## Linux/GCC

| Tiles/axis | Restrict, standard arrays | Aligned direct | Aligned + restrict |
|---:|---:|---:|---:|
| 8 | 1.0130× | 1.0130× | 1.0097× |
| 12 | 1.0079× | 0.9834× | 0.9970× |
| 16 | 1.0129× | 0.9936× | 1.0021× |
| 20 | 1.0197× | 0.9920× | 1.0005× |
| 22 | 1.0263× | 0.9984× | 1.0174× |
| 24 | 1.0241× | 0.9787× | 1.0052× |
| **Geometric mean** | **1.0173×** | **0.9931×** | **1.0053×** |

The restrict-qualified standard-array path is about **1.73% faster** geometrically, with positive gains at every tested size. The best result is side 22 at 2.63%.

Adding 64-byte alignment to the restrict path yields only about 0.53% overall improvement. The aligned-direct path alone is about 0.69% slower geometrically in this run.

## Windows/MSVC

| Tiles/axis | Restrict, standard arrays | Aligned direct | Aligned + restrict |
|---:|---:|---:|---:|
| 8 | 0.6424× | 1.0093× | 0.9898× |
| 12 | 0.9538× | 1.0666× | 0.8364× |
| 16 | 1.1066× | 1.2158× | 0.9362× |
| 20 | 1.0240× | 1.0150× | 1.0121× |
| 22 | 0.9892× | 1.0198× | 1.0211× |
| 24 | 1.0009× | 0.9997× | 1.0016× |
| **Geometric mean** | **0.9394×** | **1.0519×** | **0.9640×** |

The restrict-qualified standard-array path is about **6.06% slower** geometrically, and its side-8 measurement regresses markedly. The aligned-direct path averages 5.19% faster, but that aggregate is heavily influenced by a large side-16 result; the aligned + restrict combination remains about 3.60% slower geometrically.

These Windows timings are more variable than the Linux set. They still show that an unconditional restrict annotation is not a safe cross-platform optimisation.

## Interpretation and decision

1. GCC can use the all-pointer non-aliasing contract to gain a small but consistent speedup.
2. MSVC does not benefit from the same contract and has large size-dependent movement.
3. The aligned + restrict combination does not reliably recover the MSVC loss.
4. No hardware performance counters or target i5-10400 timings were collected.

**Decision: keep Pass60 as an optional GCC research candidate; do not add unconditional restrict qualifiers to the shared production kernel.** The serial reference and Pass51 parallel candidate remain unchanged.

Pass61 will separate read-only input/state alias constraints from writable buffer constraints to determine which part of the contract causes the compiler split.

## Reproduction

Run run_fp4_weighted_4d_restrict_pointers_windows.bat from this directory. It builds with MSVC when available, otherwise MinGW GCC, runs scalar-oracle and exactness tests, then benchmarks six lattice sizes across standard and aligned storage.
