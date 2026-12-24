# Pass51 — Bounded-Loop Balanced Tile Partition

## Objective

Pass50 showed that a flat per-tile coordinate rollover can improve GCC scheduling but can be substantially slower with MSVC. Pass51 retains equal-sized contiguous tile ranges but decodes each worker's first and last coordinates once and traverses the range using bounded nested a/b/c/d loops.

The compute body preserves Pass49's nested iteration and the same exact weighted GF(16) recurrence. The candidate changes only how contiguous tile ranges are assigned and traversed.

## Exactness and CI

- Serial, Pass49 outer-axis and Pass51 bounded-range outputs are compared byte-for-byte on every benchmark case before timing is accepted.
- Side-2 outputs are also compared to the independent decoded scalar byte oracle.
- Exactness tests cover lattice sides 2, 3 and 4 with requested worker counts 1, 2, 4, 6 and 12.
- Both Linux/GCC and Windows/MSVC compile, exactness and full benchmark jobs passed in [Pass51 workflow run #1](https://github.com/pirateal/MatrixFlow/actions/runs/51610410095).
- All 36 benchmark rows on each host reported exact_match=true and retained the 120-byte coefficient table.

## Method

Each benchmark uses four recurrence iterations, five timed repeats, the median timing, and a rotating measurement order across serial, Pass49 and Pass51. Sides are 8, 12, 16, 20, 22 and 24. Both hosted runners report four logical processors. Requested worker counts of 6, 8 and 12 deliberately test oversubscription.

Speedup is serial median divided by candidate median. Bounded/axis is Pass49 time divided by Pass51 time; values above 1 favour Pass51.

## GCC/Linux

Geometric means for the larger sides 20, 22 and 24:

| Requested workers | Pass49 axis speedup | Pass51 bounded speedup | Bounded versus axis |
|---:|---:|---:|---:|
| 2 | 1.379× | 1.778× | 1.289× |
| 4 | 1.321× | 1.518× | 1.149× |
| 6 | 1.268× | 1.625× | 1.282× |
| 8 | 1.362× | 1.684× | 1.236× |
| 12 | 1.387× | 1.719× | 1.239× |

The bounded-range traversal improved on the axis-slice traversal in all tested multi-worker configurations on this GCC host. The geometric-mean improvement ranged from about 15% to 29% for sides 20–24. This suggests the balanced tile ranges can reduce work imbalance without the compiler penalty of Pass50's per-tile coordinate increments.

## MSVC/Windows

Geometric means for sides 20, 22 and 24:

| Requested workers | Pass49 axis speedup | Pass51 bounded speedup | Bounded versus axis |
|---:|---:|---:|---:|
| 2 | 1.693× | 1.487× | 0.879× |
| 4 | 1.878× | 1.905× | 1.015× |
| 6 | 1.639× | 1.613× | 0.984× |
| 8 | 1.731× | 1.803× | 1.042× |
| 12 | 1.744× | 1.867× | 1.070× |

At four workers the bounded-range kernel was effectively tied with the existing axis partition and measured about 1.5% faster across the larger sizes. Six workers were about 1.6% slower. The 4–7% improvements at 8 and 12 requested workers occurred on a runner exposing only four logical processors and should not be treated as a general worker recommendation.

## Interpretation and decision

1. Pass51 removes the severe MSVC regression seen in Pass50 while retaining the GCC advantage of more balanced work assignment.
2. The largest and most consistent GCC gains occur on larger lattices. Side-8 still loses to parallel coordination overhead.
3. The best worker count remains compiler- and host-dependent. These hosted runners are useful for comparison but are not a substitute for measuring the target i5-10400.
4. Keep Pass51 as a separate experimental callable. Do not automatically select it or replace Pass49 yet.
5. Keep the production serial ANF path unchanged. A local Windows run of the included launcher should compare 1, 2, 4, 6, 8 and 12 workers on the actual target PC before any local worker policy is chosen.

## Reproduction

Run run_fp4_weighted_4d_bounded_partition_windows.bat from this directory. It builds with MSVC when available, otherwise MinGW GCC, runs the exactness/scalar-oracle suite, then benchmarks six sides and six worker counts.

A single larger case can be run with:

    fp4_weighted_4d_bounded_partition.exe --tiles 24 --iterations 4 --repeats 5 --threads 6
