# Pass57 — Two-Neighbour d-Axis Staging

## Objective

Pass57 reduces Pass56's eight-neighbour local staging array from 256 bytes to a two-neighbour d-axis pair (64 bytes). The candidate explicitly loads the negative and positive contiguous d-axis neighbours into two local P4 records, while reading the other six directional neighbours directly.

It uses the same 2×2 factorial comparison: standard or 64-byte-aligned arrays, each with direct or d-pair staged reads.

## Exactness and CI

- All four variants are checked byte-for-byte against the preferred serial Pass47/ANF kernel before timing.
- Side-2 also checks against the independent decoded scalar byte oracle.
- Tests cover sides 2, 3 and 4 and confirm all aligned array bases are 64-byte aligned.
- Linux/GCC and Windows/MSVC compilation, exactness tests and all six-size sweeps passed in [Pass57 workflow run #1](https://github.com/pirateal/MatrixFlow/actions/runs/51708097901).
- All 24 benchmark records reported exact_match=true and retained the 120-byte coefficient table.

## Method

Each case performs four recurrence iterations and seven timed repeats. Reported timings are medians, with measurement order rotated among standard-direct, aligned-direct, standard d-pair and aligned d-pair. Sides 8, 12, 16, 20, 22 and 24 were tested.

Gain is standard-direct time divided by candidate time; values above 1 are faster.

## Linux/GCC

| Tiles/axis | Alignment only | d-pair staging | Alignment + d-pair |
|---:|---:|---:|---:|
| 8 | 0.9889× | 0.9259× | 0.9213× |
| 12 | 0.9956× | 0.9536× | 0.9597× |
| 16 | 0.9808× | 0.9523× | 0.9553× |
| 20 | 0.9901× | 0.9471× | 0.9524× |
| 22 | 0.9913× | 0.9430× | 0.9512× |
| 24 | 0.9811× | 0.9503× | 0.9572× |
| **Geometric mean** | **0.9880×** | **0.9453×** | **0.9494×** |

The d-pair staged candidate was approximately **5.47% slower** overall. The aligned d-pair combination was approximately 5.06% slower. Alignment alone was also slightly slower in this particular run.

## Windows/MSVC

| Tiles/axis | Alignment only | d-pair staging | Alignment + d-pair |
|---:|---:|---:|---:|
| 8 | 1.0052× | 0.6758× | 0.6801× |
| 12 | 0.9977× | 0.6676× | 0.6694× |
| 16 | 0.9952× | 0.6666× | 0.6774× |
| 20 | 0.9940× | 0.6552× | 0.6647× |
| 22 | 1.0896× | 0.6876× | 0.6691× |
| 24 | 0.9803× | 0.5639× | 0.6154× |
| **Geometric mean** | **1.0097×** | **0.6514×** | **0.6623×** |

MSVC's d-pair staging candidate was approximately **34.86% slower** overall. Alignment alone was about 0.97% faster geometrically, though the side-22 result is an unusually large single-case gain and should not be generalized.

## Interpretation and decision

The smaller local array did not solve the compiler cost. The staged pair is read through a runtime direction branch inside the bit-plane loop, and MSVC appears particularly sensitive to this added indirection and live state. The measurements show no case for promoting the staged pair.

**Decision: reject Pass57 d-pair staging.** Keep it as a measured negative result, with no production changes.

The next candidate changes the dataflow rather than creating another per-tile staging array: maintain a sliding register window across the contiguous d row. A tile already loaded as the current center becomes the next tile's negative-d neighbour, potentially removing duplicate loads without a separate pair-array lookup.

## Reproduction

Run run_fp4_weighted_4d_d_pair_staging_windows.bat from this directory. It builds with MSVC when available, otherwise MinGW GCC, runs exactness and scalar-oracle checks, then benchmarks all four factorial variants at six lattice sizes.
