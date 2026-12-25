# Pass53 — Two-Axis Cache-Block Traversal Experiment

## Objective

Pass53 tests whether blocking the weighted 4D FP4 lattice across its b and c tile axes improves memory reuse. Each b/c block retains the full contiguous d run, so the local 4D tile shape and all GF(16), coefficient-table and ANF S-box operations remain unchanged.

The candidate changes only the order in which output tiles are visited. It compares 25 combinations of b/c block extents (1, 2, 4, 8 and 16, limited to twice the current lattice side) against the preferred serial Pass47/ANF traversal.

## Exactness and CI

- Every candidate output is compared byte-for-byte against the preferred serial result before its timing is accepted.
- Side-2 tests are also compared against the independent decoded scalar byte oracle.
- Exactness tests cover sides 2, 3 and 4.
- GCC/Linux and MSVC/Windows compilation, exactness tests and all six-size benchmark sweeps passed in [Pass53 workflow run #1](https://github.com/pirateal/MatrixFlow/actions/runs/51705598105).
- Both hosts produced 150 benchmark records, all with exact_match=true and the 120-byte coefficient table.

## Method

Each lattice case performs four recurrence iterations. The serial and each blocked candidate are warmed up, then measured for five repeats using median milliseconds. Lattice sizes are 8, 12, 16, 20, 22 and 24 tiles per axis.

The benchmark is single-threaded and isolates traversal order from worker scheduling. It does not use hardware performance counters, so these timings do not directly measure cache hits, misses or memory bandwidth.

Speedup is serial median divided by blocked median. A value below 1 means the blocked traversal is slower.

## Best candidate per size — Linux/GCC

| Tiles/axis | Best b×c block | Best speedup | Interpretation |
|---:|---:|---:|---|
| 8 | 1×1 | 0.9643× | 3.57% slower |
| 12 | 2×16 | 0.9745× | 2.55% slower |
| 16 | 8×16 | 0.9732× | 2.68% slower |
| 20 | 4×16 | 0.9679× | 3.21% slower |
| 22 | 2×8 | 0.9701× | 2.99% slower |
| 24 | 1×16 | 0.9692× | 3.08% slower |

Geometric mean of the best blocked candidate per size: **0.9699×**, approximately **3.0% slower** than the serial row-major traversal.

## Best candidate per size — Windows/MSVC

| Tiles/axis | Best b×c block | Best speedup | Interpretation |
|---:|---:|---:|---|
| 8 | 8×2 | 1.0121× | 1.21% faster |
| 12 | 16×16 | 0.9646× | 3.54% slower |
| 16 | 16×16 | 0.9545× | 4.55% slower |
| 20 | 1×1 | 0.9594× | 4.06% slower |
| 22 | 1×1 | 0.9590× | 4.10% slower |
| 24 | 1×16 | 0.9574× | 4.26% slower |

Geometric mean of the best blocked candidate per size: **0.9676×**, approximately **3.2% slower** overall. The small side-8 win is only about 1.2% and does not carry to the larger working sets.

## Decision

**Do not promote Pass53 cache blocking.** Across both compilers, the best per-size candidate remains slower overall. The extra nested block loops and non-sequential traversal of output rows appear to cost more than the additional b/c neighbour locality saves.

The original row-major nested a/b/c/d order remains the reference traversal. This is a measured negative result; it is not evidence that the lattice has no cache-locality opportunities.

A more promising next experiment should preserve sequential output writes while changing data placement or reusing neighbour data within a contiguous d run. Candidate approaches include cache-line alignment, read-only neighbour staging and register reuse. Any such experiment must remain separate until it beats the existing kernel on both compilers.

## Reproduction

Run run_fp4_weighted_4d_cache_blocking_windows.bat from this directory. It builds with MSVC when available, otherwise MinGW GCC, runs the scalar-oracle and exactness suite, then benchmarks six lattice sizes and the tested b/c block combinations.
