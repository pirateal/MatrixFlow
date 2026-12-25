# Pass65 — Residue-Table Construction and Break-Even Sweep

## Objective

Pass65 extends Pass64 by including the one-time cost of building the per-tile residue array. Pass64 showed that reading a precomputed residue can help the steady-state kernel, but its table construction was outside the timed interval. Pass65 compares:

- computed path: calculate (3a + 5b + 7c + 11d) mod 15 inside each tile update;
- precomputed path: build one byte per tile once, then use that byte during every recurrence step.

The 120-byte Pass47 coefficient table remains unchanged. The residue array is separate and contains exactly side^4 bytes.

## Exactness and CI

- The computed and precomputed paths are checked byte-for-byte against the preferred serial Pass47/ANF result.
- Side-2 additionally compares against the independent decoded scalar byte oracle.
- The setup timer includes vector allocation and filling the residue array. A checksum is performed after the timed interval so the compiler cannot remove the residue writes.
- The total precomputed cost is calculated as one table build plus the precomputed kernel time.
- GCC/Linux and MSVC/Windows passed all exactness tests and all 36 side/iteration combinations in [Pass65 workflow run #2](https://github.com/pirateal/MatrixFlow/actions/runs/51713653077).
- All 72 benchmark outputs report exact_match=true.

## Method

Lattice sides are 8, 12, 16, 20, 22 and 24. Each side is tested with 1, 2, 4, 8, 16 and 32 recurrence iterations. Each case uses 15 repeats and median timing.

The reported end-to-end speedup is computed_kernel_ms divided by the sum of table_build_ms and precomputed_kernel_ms. A value above 1 means precomputation is faster even after its one-time setup cost. The precomputed table is built once per lattice and reused over all recurrence iterations.

The test reuses the same initial state and input for each comparison. It is a kernel-level amortisation model; it does not include loading model weights, allocating the main state/input arrays, or other application setup unrelated to residue generation.

## Linux/GCC

The residue table build cost ranges from approximately 0.0037 ms at side 8 to 0.276 ms at side 24.

Across every tested side and iteration count, precomputation failed to break even. Geometric mean speedup including table construction is approximately **0.9513×**, or about **4.9% slower** overall.

| Tiles/axis | Table bytes | Geomean speedup across 1–32 iterations | Result |
|---:|---:|---:|---|
| 8 | 4,096 | 0.9582× | 4.2% slower |
| 12 | 20,736 | 0.9509× | 4.9% slower |
| 16 | 65,536 | 0.9526× | 4.7% slower |
| 20 | 160,000 | 0.9475× | 5.3% slower |
| 22 | 234,256 | 0.9488× | 5.1% slower |
| 24 | 331,776 | 0.9498× | 5.0% slower |

There was no measured break-even by 32 recurrence iterations at any lattice size. In this GCC build, the residue lookup cost outweighs the saved residue arithmetic, even after the setup cost becomes small relative to the recurrence.

## Windows/MSVC

The table build cost ranges from approximately 0.004 ms at side 8 to 0.33 ms at side 24.

| Tiles/axis | Table bytes | Geomean speedup across 1–32 iterations | Result |
|---:|---:|---:|---|
| 8 | 4,096 | 1.0123× | 1.2% faster |
| 12 | 20,736 | 1.0922× | 9.2% faster |
| 16 | 65,536 | 1.0124× | 1.2% faster |
| 20 | 160,000 | 1.0157× | 1.6% faster |
| 22 | 234,256 | 1.0146× | 1.5% faster |
| 24 | 331,776 | 1.0173× | 1.7% faster |

The Windows aggregate is **1.0270×**, about 2.7% faster across all rows. However, the side-12 and side-16 data contains large iteration-specific swings. The more consistent large-side result is sides 20, 22 and 24, which average approximately **1.59% faster** geometrically across all tested iteration counts.

The observed first break-even values in the 15-repeat run were side 8 at 1 iteration, side 12 and 16 at 2 iterations, and sides 20, 22 and 24 at 1 iteration. These are hosted-runner observations, not robust universal thresholds: some side/iteration cells remain noisy despite interleaved timing.

## Decision

**Do not promote residue precomputation as a cross-platform default.**

- GCC/Linux: reject for this kernel configuration; no break-even by 32 iterations.
- Windows/MSVC: retain as an optional candidate for larger steady-state lattices, where the measured gain was around 1.5–1.7% after setup.
- Do not select a side-specific or iteration-specific threshold from this hosted data alone.

The precomputation table is small relative to the full lattice payload, but the lookup adds memory traffic. On GCC, the arithmetic residue calculation is cheaper than this additional access. MSVC's compiler/runtime combination appears to benefit slightly at larger sizes.

The serial Pass47/ANF production path and optional Pass51 worker path remain unchanged. A local i5-10400 benchmark is required before introducing any machine-specific residue policy.

## Reproduction

Run run_fp4_weighted_4d_residue_amortization_windows.bat from this directory. It builds with MSVC when available, otherwise MinGW GCC, runs scalar-oracle and setup-accounting exactness tests, then benchmarks six lattice sides and six recurrence lengths with 15 repeats.
