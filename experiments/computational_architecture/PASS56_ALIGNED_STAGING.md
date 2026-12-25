# Pass56 — Aligned Storage × Neighbour-Read Staging

## Objective

Pass56 combines the Pass54 64-byte-aligned tile-array experiment with explicit neighbour-read staging. It uses a 2×2 factorial comparison so alignment and staging effects can be distinguished:

1. Standard std::vector storage, direct indexed neighbour reads.
2. 64-byte-aligned state/input/ping-pong arrays, direct indexed neighbour reads.
3. Standard std::vector storage, eight neighbour P4 records staged into tile-local storage.
4. 64-byte-aligned arrays, eight neighbour P4 records staged into tile-local storage.

All four variants run the same pointer-based row-major a/b/c/d kernel. The center tile and external input are loaded once per tile in both direct and staged variants; the only kernel difference is whether the eight neighbour P4 values are explicitly copied into a local array before the directional operations.

## Exactness and CI

- Every one of the four variants is compared byte-for-byte with the preferred serial Pass47/ANF result before timing is accepted.
- Side-2 is additionally compared with the independent decoded scalar byte oracle.
- Tests cover lattice sides 2, 3 and 4 and assert all aligned array bases are 64-byte aligned.
- Linux/GCC and Windows/MSVC builds, exactness tests and all six-size benchmark sweeps passed in [Pass56 workflow run #1](https://github.com/pirateal/MatrixFlow/actions/runs/51707753359).
- All 24 timed rows returned exact_match=true and retained the 120-byte coefficient table.

## Method

Each case runs four recurrence iterations with seven timed repeats, reports medians and rotates measurement order among the four variants. The six tested lattice sides are 8, 12, 16, 20, 22 and 24.

The direct variant is the denominator. Gain is direct-standard time divided by candidate time. Values above 1 are faster. The comparison is internally controlled: alignment and staging are the only changed factors within the same Pass56 pointer kernel. The exact absolute timing baseline is not identical to Pass54's earlier kernel because Pass56 explicitly hoists the center P4 and input P4 into local values in both direct and staged variants.

## Linux/GCC

| Tiles/axis | Alignment only | Staging only | Alignment + staging |
|---:|---:|---:|---:|
| 8 | 1.0058× | 1.0322× | 1.0369× |
| 12 | 0.9996× | 1.0290× | 1.0347× |
| 16 | 1.0073× | 0.9135× | 0.9114× |
| 20 | 1.0065× | 1.0303× | 1.0384× |
| 22 | 1.0038× | 1.0327× | 1.0361× |
| 24 | 1.0031× | 1.0288× | 1.0300× |
| **Geometric mean** | **1.0043×** | **1.0101×** | **1.0135×** |

Alignment alone averaged about 0.43% faster. Staging alone averaged about 1.01% faster, but it regressed 8.65% at side 16. The combined variant averaged 1.35% faster, also with an 8.86% side-16 regression. The aggregate gain is therefore not consistent across working-set sizes.

## Windows/MSVC

| Tiles/axis | Alignment only | Staging only | Alignment + staging |
|---:|---:|---:|---:|
| 8 | 0.9983× | 0.9385× | 0.9400× |
| 12 | 0.9967× | 0.9224× | 0.9247× |
| 16 | 1.0052× | 0.9343× | 0.9345× |
| 20 | 0.9918× | 0.9263× | 0.9235× |
| 22 | 0.9999× | 0.9268× | 0.9252× |
| 24 | 1.0215× | 0.9493× | 0.9437× |
| **Geometric mean** | **1.0022×** | **0.9329×** | **0.9319×** |

Alignment alone was effectively neutral overall (about 0.22% faster). Explicit neighbour staging was about **6.71% slower** geometrically, and the combined aligned/staged variant was about **6.81% slower**.

## Interpretation

1. The eight-neighbour staging array represents 256 bytes of P4 values per tile. This may increase register pressure and spills, particularly under MSVC's generated code.
2. GCC can benefit modestly at several sizes, but the side-16 regression shows that the staging effect depends on working-set and compiler behaviour.
3. Alignment alone provides only a fraction of a percent in this controlled comparison.
4. No hardware performance counters were collected; the results are wall-clock timing, not direct cache-miss or memory-bandwidth measurements.

## Decision

**Do not promote explicit eight-neighbour staging or the combined variant.** The MSVC regression is too large, and the GCC result is too size-sensitive to justify a universal implementation.

The best next memory experiment should stage a smaller unit, such as only the two d-axis neighbours or one directional pair at a time, rather than all eight neighbours. This reduces temporary live data and tests whether local reuse can be gained without the 256-byte per-tile staging footprint.

Keep the serial production kernel and Pass51 optional parallel path unchanged.

## Reproduction

Run run_fp4_weighted_4d_aligned_staging_windows.bat from this directory. It builds with MSVC when available, otherwise MinGW GCC, runs exactness and scalar-oracle checks, then benchmarks all four factorial variants at sides 8, 12, 16, 20, 22 and 24.
