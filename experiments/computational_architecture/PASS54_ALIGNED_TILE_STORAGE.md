# Pass54 — 64-Byte-Aligned Weighted 4D Tile Storage

## Objective

Pass54 tests whether aligning the weighted 4D FP4 state, input and ping-pong arrays to 64-byte cache-line boundaries helps the existing bit-sliced recurrence.

Each P4 contains four 64-bit planes (32 bytes). With ordinary std::vector allocations, the base address may be offset from a 64-byte cache-line boundary. Depending on that offset, some 32-byte P4 records can straddle a cache line. Pass54 compares ordinary vector-backed arrays with four independently allocated 64-byte-aligned arrays.

The pointer kernel retains the same row-major a/b/c/d traversal, 120-byte Pass47 coefficient table, GF(16) operations and Pass44 ANF S-box. Only the storage alignment changes.

## Exactness and CI

- Every candidate output is compared byte-for-byte with the preferred serial Pass47/ANF result.
- Side-2 also checks the decoded output against the independent scalar byte oracle.
- The test asserts all four aligned allocations have address modulo 64 equal to zero.
- GCC/Linux and MSVC/Windows compilation, exactness tests and six-size benchmark sweeps passed in [Pass54 workflow run #1](https://github.com/pirateal/MatrixFlow/actions/runs/51706128005).
- All 12 benchmark records returned exact_match=true and retained the 120-byte coefficient table.

## Method

The benchmark performs four recurrence iterations with seven timed repeats, reporting median milliseconds. It compares the standard vector-backed source, input and ping-pong buffers against equivalent 64-byte-aligned buffers. The state copy and recurrence are timed in both variants; allocation and initial setup of the aligned buffers are outside the timed region.

Four active arrays are accounted as 128 bytes per tile: state, input, current and next. This is a logical working-set payload, not a claim about total process RSS or measured cache occupancy.

The standard allocation offsets are reported directly in each JSON row. Aligned allocations are required to report zero modulo 64. No hardware cache-miss counters are available in this run.

## Linux/GCC results

| Tiles/axis | Four-array payload | Standard base offsets (state/input/A/B) | Speedup |
|---:|---:|---|---:|
| 8 | 0.50 MiB | 32 / 16 / 48 / 0 | 1.0029× |
| 12 | 2.53 MiB | 16 / 16 / 32 / 48 | 1.0327× |
| 16 | 8.00 MiB | 16 / 16 / 32 / 48 | 1.0081× |
| 20 | 19.53 MiB | 16 / 16 / 32 / 48 | 1.0090× |
| 22 | 28.61 MiB | 16 / 16 / 32 / 48 | 1.0027× |
| 24 | 40.50 MiB | 16 / 16 / 32 / 48 | 1.0133× |

Geometric-mean speedup across all sizes: **1.0114×** (about **1.14% faster**). Across sides 12–24 it is 1.0131×. The largest measured result was at side 12; gains were otherwise around 0.3–1.3%.

## Windows/MSVC results

| Tiles/axis | Four-array payload | Standard base offsets (state/input/A/B) | Speedup |
|---:|---:|---|---:|
| 8 | 0.50 MiB | 32 / 32 / 0 / 32 | 1.0373× |
| 12 | 2.53 MiB | 32 / 32 / 0 / 0 | 1.0001× |
| 16 | 8.00 MiB | 32 / 32 / 32 / 32 | 1.0018× |
| 20 | 19.53 MiB | 32 / 32 / 32 / 32 | 1.0003× |
| 22 | 28.61 MiB | 32 / 32 / 32 / 32 | 1.0017× |
| 24 | 40.50 MiB | 32 / 32 / 32 / 32 | 0.9990× |

Geometric-mean speedup across all sizes: **1.0066×** (about **0.66% faster**). Across sides 12–24 it is only 1.0006×. Most ordinary MSVC allocations already began on 32-byte boundaries, meaning each 32-byte tile stayed within a 64-byte line even though the base was not always 64-byte aligned.

## Interpretation and decision

1. The candidate is exact and has a small positive geometric mean on both hosted compiler paths.
2. The stronger Linux result is consistent with more standard allocations starting at offsets 16 or 48, where a 32-byte tile can straddle a 64-byte line.
3. The Windows/MSVC larger-lattice result is effectively neutral because its ordinary allocations were already 32-byte aligned.
4. The isolated side-8 Windows gain is not enough to justify a broad promotion; small working-set timing is more vulnerable to noise.
5. No hardware performance counters were collected, so this is timing evidence, not a direct cache-miss measurement.

**Decision: retain Pass54 as an optional storage candidate; do not replace the production allocator yet.** The next decision should be based on the target i5-10400 run, where standard allocation alignment must be measured on the actual Windows runtime. Alignment itself is inexpensive, but changing the allocator affects multiple kernels and should be justified by repeatable workload-level gains.

## Reproduction

Run run_fp4_weighted_4d_aligned_storage_windows.bat from this directory. It builds with MSVC when available, otherwise MinGW GCC, checks scalar and differential exactness, then benchmarks sides 8, 12, 16, 20, 22 and 24.
