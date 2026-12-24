# Pass50 — Balanced Contiguous Tile Partition Comparison

## Objective

Pass49 partitions the weighted 4D lattice by whole outer-axis (a) slices. That keeps each worker's output contiguous and gives the compiler the original nested a/b/c/d loop structure, but worker loads can differ by a complete a slice when the worker count does not divide the lattice side.

Pass50 compares the existing Pass49 partition against equal-sized contiguous ranges over the row-major tile array. The candidate decodes each worker's first (a,b,c,d) coordinate once, then advances those coordinates while processing its linear tile interval. Both implementations use the same Pass47 coefficient table, Pass44 ANF S-box, GF(16) operations and persistent-worker barrier.

## Exactness and build status

- Every measured output was checked byte-for-byte against the serial Pass47/ANF kernel before its timing was accepted.
- Side-2 cases were also compared against the independent decoded scalar byte oracle.
- Exactness tests cover sides 2, 3 and 4, requested worker counts 1, 2, 4, 6 and 12.
- Both GCC/Linux and MSVC/Windows compile, exactness and full benchmark jobs passed in [Pass50 workflow run #1](https://github.com/pirateal/MatrixFlow/actions/runs/51609683311).
- All benchmark outputs report exact_match=true; all retained the 120-byte coefficient table.

## Method

The benchmark uses four lattice iterations, five timed repeats and the median per implementation. It rotates timing order among serial, Pass49 outer-axis and Pass50 flat-range kernels. Each host exposes four logical processors; worker counts through 12 deliberately include oversubscription.

The tested sides are 8, 12, 16, 20, 22 and 24. Speedup is serial median divided by candidate median. Flat/axis is Pass49 outer-axis time divided by Pass50 flat-range time; values above 1 favour Pass50.

## GCC/Linux results

For the larger sides 20, 22 and 24, geometric-mean ratios were:

| Requested workers | Pass49 axis speedup | Pass50 flat speedup | Flat versus axis |
|---:|---:|---:|---:|
| 2 | 1.389× | 1.632× | 1.175× |
| 4 | 1.302× | 1.578× | 1.213× |
| 6 | 1.245× | 1.428× | 1.147× |
| 8 | 1.255× | 1.566× | 1.248× |
| 12 | 1.287× | 1.487× | 1.156× |

On this GCC build, balanced contiguous ranges beat whole-axis partitioning at every tested multi-worker count for sides 20–24. The strongest relative improvement was with eight requested workers (24.8% lower median time than the axis-slice candidate), although that runner exposed only four logical processors. Oversubscription results should not be treated as a recommendation for another CPU.

Small side-8 workloads did not benefit from parallelism; coordination cost remained larger than the available tile work.

## MSVC/Windows results

For the same larger sides 20, 22 and 24, geometric-mean ratios were:

| Requested workers | Pass49 axis speedup | Pass50 flat speedup | Flat versus axis |
|---:|---:|---:|---:|
| 2 | 1.628× | 0.605× | 0.372× |
| 4 | 1.882× | 1.041× | 0.553× |
| 6 | 1.622× | 0.855× | 0.527× |
| 8 | 1.762× | 1.042× | 0.592× |
| 12 | 1.776× | 1.011× | 0.589× |

MSVC strongly favoured the original nested-loop outer-axis partition. The Pass50 per-tile coordinate rollover candidate was approximately 41–63% slower than Pass49, depending on worker count, and frequently erased the benefit of parallel execution.

## Decision

**Do not promote Pass50's per-tile flat-range kernel.** It is an instructive compiler-dependent result, not a portable improvement.

The existing Pass49 outer-axis partition remains the better cross-platform choice. The serial kernel remains the production default; parallel execution remains an optional measured path.

The result suggests that the next candidate should preserve the compiler-friendly nested loop structure while splitting contiguous work more finely at worker boundaries. Pass51 will test that approach by decoding each worker's start/end coordinates once and using bounded nested loops, avoiding per-tile coordinate increments.
