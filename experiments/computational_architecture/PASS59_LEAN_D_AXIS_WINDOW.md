# Pass59 — Lean Sliding d-Axis Window

## Objective

Pass59 refines Pass58's sliding d-axis register window to reduce live data. Pass58 retained four P4 values per row, including a saved copy of the row's first tile for periodic wraparound. Pass59 removes that saved copy and reloads the row start at the wrap boundary. It also binds the center tile by reference rather than copying it into another P4 temporary.

The direct and rolling variants otherwise use the same pointer-based row-major kernel. Standard and 64-byte-aligned arrays are measured as a second independent factor.

## Exactness and CI

- Every direct/rolling and standard/aligned variant is compared byte-for-byte against the preferred serial Pass47/ANF result before timing is accepted.
- Side-2 is additionally checked against the independent decoded scalar byte oracle.
- Tests cover sides 2, 3 and 4, exercising periodic wraparound at the minimum supported row size.
- Both GCC/Linux and MSVC/Windows compile, exactness and full six-size benchmark jobs passed in [Pass59 workflow run #1](https://github.com/pirateal/MatrixFlow/actions/runs/51708745363).
- All 24 benchmark records report exact_match=true and retain the 120-byte coefficient table.

## Method

Each case performs four recurrence iterations with seven timed repeats. Median timings are reported, with order rotated among standard-direct, aligned-direct, standard-rolling and aligned-rolling variants. Lattice sides are 8, 12, 16, 20, 22 and 24.

Gain is standard-direct time divided by candidate time; values above 1 are faster.

## Linux/GCC

| Tiles/axis | Alignment only | Lean rolling | Alignment + lean rolling |
|---:|---:|---:|---:|
| 8 | 1.0039× | 0.9996× | 1.0187× |
| 12 | 1.0017× | 0.9902× | 0.9944× |
| 16 | 0.9908× | 1.0006× | 0.9914× |
| 20 | 0.9991× | 0.9958× | 0.9963× |
| 22 | 1.0043× | 1.0014× | 0.9991× |
| 24 | 0.9976× | 0.9980× | 0.9991× |
| **Geometric mean** | **0.9996×** | **0.9976×** | **0.9998×** |

The lean rolling candidate is about 0.24% slower overall, effectively neutral on this GCC runner. Removing the saved first-tile value did not preserve Pass58's small positive trend. The aligned + rolling combination is effectively tied with the standard direct kernel, with the side-8 result contributing most of its gain.

## Windows/MSVC

| Tiles/axis | Alignment only | Lean rolling | Alignment + lean rolling |
|---:|---:|---:|---:|
| 8 | 0.9676× | 0.9612× | 0.9766× |
| 12 | 0.9954× | 0.9744× | 0.9686× |
| 16 | 1.0026× | 0.9805× | 0.9801× |
| 20 | 1.0044× | 0.9664× | 0.9802× |
| 22 | 0.9601× | 0.9705× | 0.9649× |
| 24 | 1.0174× | 1.0471× | 1.1201× |
| **Geometric mean** | **0.9910×** | **0.9829×** | **0.9970×** |

The lean rolling path is about 1.71% slower geometrically. The combined aligned + rolling path is only about 0.30% slower overall, but its 12% side-24 result is an isolated outlier and other sizes regress. There is no consistent cross-size speedup.

## Interpretation and decision

1. Removing the saved wrap tile reduces live values, but it does not make the rolling path consistently faster.
2. GCC remains essentially neutral; MSVC is slower overall.
3. The large side-24 Windows result for the combined variant is not enough to justify promotion when other sizes move in the opposite direction.
4. These tests do not provide hardware performance counters or target i5-10400 measurements.

**Decision: do not promote Pass59.** Keep the original row-major serial kernel as the reference, and leave Pass51 as the optional parallel path.

The next experiment tests explicit non-aliasing guarantees for the separate state, input, current and next arrays. Unlike repeated staging strategies, this gives the compiler a concrete alias-analysis contract that may improve load scheduling without changing the lattice's dataflow.

## Reproduction

Run run_fp4_weighted_4d_lean_d_rolling_window_windows.bat from this directory. It builds with MSVC when available, otherwise MinGW GCC, runs scalar-oracle/exactness tests, then benchmarks the six-size factorial sweep.
