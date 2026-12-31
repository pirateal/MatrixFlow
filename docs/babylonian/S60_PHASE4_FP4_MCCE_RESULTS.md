# S60 Phase 4 — FP4 bridge and MCCE integration

Date: 2026-12-31  
Branch: `matrixflow-babylonian-s60-v1`  
Validated workflow: [run 52915093878](https://github.com/pirateal/MatrixFlow/actions/runs/52915093878)  
Validated commit: `058e9eb61a1b20ad7948f048d6160ec7d3fd3489`

## What was implemented

### 1. Six-plane S60-to-FP4 logic bridge

Files:

- `experiments/babylonian_s60/fp4_bridge.py`
- `experiments/babylonian_s60/test_fp4_bridge.py`
- `experiments/babylonian_s60/bench_fp4_bridge.c`

A valid S60 digit has six information bits (0..59). The bridge represents 64 independent digits as six 64-bit planes. Each plane is one Boolean signal across 64 lanes. The two-nibble FP4 storage grouping can carry the six valid bits, while codes 60..63 remain reserved and are rejected.

The adder performs a six-stage bit-sliced ripple addition, forms a parallel overflow mask for values 60..119, and conditionally adds 68 modulo 128 (equivalent to subtracting 60). The outgoing mask is the base-60 carry for each lane.

Correctness coverage:

- All 60 x 60 x 2 = 7,200 single-digit input/carry states, broadcast over 64 lanes.
- 500 deterministic randomized batches with independent values and carry-ins in every lane.
- All 60 valid digits round-trip through the six-plane transpose.
- Invalid/reserved codes and invalid masks are rejected.
- Native C output and carry flags are checked against scalar arithmetic for five working-set sizes.

This is a Boolean/bit-sliced CPU implementation of the S60 circuit model. It is not a new physical FP4 arithmetic instruction and it does not remove CPU execution.

### 2. Reuse of the existing MatrixFlow Cache Compute Engine (MCCE)

File:

- `experiments/babylonian_s60/s60_mcce_adapter.c`

The adapter includes the existing `experiments/cache_compute/cache_compute_engine.c` translation unit and reuses its exact static cache discovery and planning functions:

- `detect_cache()`
- `make_tile_plan()`
- `cache_tile()`
- `lattice_offset()`
- `integer_sqrt()`
- `median()`

This is deliberately a thin research adapter, not a second cache manager. A future cleanup can expose MCCE's cache planner through a shared header/API; this experiment avoids changing the existing MCCE engine.

The adapter compares four implementations of identical unsigned S60 digit addition with per-lane carry-in:

- **Flat scalar:** ordinary byte-per-digit array, one full pass.
- **MCCE nested scalar:** same byte-per-digit operation, traversed through the existing L3/L2/L1 tile plan.
- **MCCE nested six-plane:** six-plane Boolean adder, with input/output transposition included, using the same nested tile plan.
- **4D lattice six-plane:** the same bit-sliced operation, with values stored and traversed in the existing MCCE 32x32 cell-major 4D layout: `[outer_row][outer_col][inner_row][inner_col]`.

All strategies are checked against the exact scalar base-60 result and carry. Hashes are computed in logical row-major order, so physical layout cannot conceal a mismatch.

The five working-set sizes are 256 KiB, 1 MiB, 4 MiB, 16 MiB and 64 MiB per input array. The adapter records actual OS-visible L1/L2/L3 cache values and the MCCE-derived tile sizes on each runner.

## Hosted validation

Run 52915093878 passed on both Ubuntu x86-64 and Ubuntu ARM64:

- 20/20 Python tests passed on each architecture.
- All native C benchmarks compiled with `-O3 -std=c11 -Wall -Wextra -Werror`.
- The original S60 arithmetic, carry-table and packed-six checks passed.
- Six-plane bridge correctness passed at all five working-set sizes.
- MCCE/S60 scalar, bit-plane and 4D lattice correctness passed at all five working-set sizes.
- JSONL report validation passed on both architectures.
- Per-architecture artifacts were uploaded by the workflow.

## MCCE/S60 measurements

Median nanoseconds per S60 digit from this hosted allocation:

| Architecture | Working set | Flat scalar | Nested MCCE scalar | Nested six-plane | 4D lattice six-plane |
|---|---:|---:|---:|---:|---:|
| x86-64 | 256 KiB | 0.364 | 0.367 | 9.132 | 8.434 |
| x86-64 | 1 MiB | 0.363 | 0.365 | 9.116 | 8.408 |
| x86-64 | 4 MiB | 0.369 | 0.371 | 9.114 | 8.440 |
| x86-64 | 16 MiB | 0.422 | 0.391 | 9.124 | 8.446 |
| x86-64 | 64 MiB | 0.441 | 0.425 | 10.940 | 9.451 |
| ARM64 | 256 KiB | 1.252 | 0.625 | 3.851 | 5.124 |
| ARM64 | 1 MiB | 1.455 | 0.627 | 3.852 | 5.111 |
| ARM64 | 4 MiB | 1.249 | 0.628 | 3.874 | 5.119 |
| ARM64 | 16 MiB | 1.297 | 0.628 | 3.857 | 5.116 |
| ARM64 | 64 MiB | 1.333 | 0.630 | 3.860 | 5.119 |

### Interpretation

1. **MCCE cache tiling is promising for this S60 workload on the tested ARM64 allocation.** Nested scalar tiling measured about 2.0–2.3x faster than the flat scalar pass across the five sizes.
2. **The same scalar tiling did not materially improve the tested x86-64 allocation** at the smaller sizes; it was about neutral there and modestly faster at 16–64 MiB (about 1.04–1.08x). This is an architecture/allocation-specific result, not a universal rule.
3. **The current six-plane implementation is not a performance win.** On x86-64 it took about 8.4–10.9 ns/digit versus 0.36–0.44 ns/digit for flat scalar. On ARM64 it took about 3.85–5.12 ns/digit versus 1.25–1.46 ns/digit for flat scalar.
4. **The 4D lattice is not automatically faster.** It modestly reduced the x86-64 six-plane time relative to nested six-plane, but it was slower than nested six-plane on ARM64. The physical layout is now tested for exactness and measured, rather than assumed beneficial.
5. The hosted runs are single allocations with five timed samples per profile. They establish a useful direction, not a final stable ranking. Repeat across fresh runner allocations before promoting any strategy.

## Next engineering gates

- Preserve the six-plane algorithm as a correctness reference, but optimize the transpose or store S60 data natively in bit-plane form before reconsidering it as a performance path.
- Repeat the MCCE scalar tile comparison across fresh x86-64 and ARM64 allocations to determine whether the ARM64 improvement is stable.
- Explore vectorized bit-plane transpose and block-unpack/repack. The existing scalar packed-six result already showed that reduced storage alone does not offset per-digit extraction overhead.
- Add S60 multiplication and reciprocal-table kernels only after the addition bridge and cache adapter are stable.
- Keep distributed S60 execution deferred until the local representations have a clear correctness and performance contract.

## Reproduction

The Babylonian workflow compiles and runs the entire experiment on both architectures:

`.github/workflows/matrixflow-babylonian-s60.yml`

The run artifacts contain runner/cache metadata and raw benchmark JSON/JSONL. No changes were made to `main`; all work remains on `matrixflow-babylonian-s60-v1`.
