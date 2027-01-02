# MatrixFlow cache and lattice experiment — 2027-01-02

## Question

Does replacing a simple row-major evaluation schedule with multidimensional
wavefront tiles improve locality for a connected MatrixFlow-style lattice?

## Circuit

The benchmark constructs a 2-D directed acyclic circuit. Every node is a
4-bit LUT2 descriptor and consumes the computed output of its north and west
neighbours. The top row and left column consume primary boundary inputs.
This is a genuine dependency graph, not an independent per-element loop.

Two schedules evaluate exactly the same circuit:

1. Row-major topological traversal.
2. Anti-diagonal wavefront traversal of square tiles (8, 16, 32, or 64).
   North and west predecessor tiles are complete before a tile is evaluated.

Every run compares the complete output arrays and checksum. A mismatch fails
the benchmark. Seven paired timings are collected per tile size, alternating
which schedule runs first. Reported ratios are paired medians.

## Host and method

The available execution host reported x86_64, Intel Xeon Platinum 8573C,
3 visible vCPUs, 96 KiB L1d (reported as 2 instances), 4 MiB L2 (2 instances),
and 260 MiB L3. It is a virtualised KVM environment. These are host-reported
properties, not proof of dedicated physical-core access.

Compiled with:

```sh
cc -std=c11 -O3 -Wall -Wextra -Werror -pedantic cache_layout_bench.c -o cache_layout_bench
./cache_layout_bench
```

## Initial observations

The full run passed output-equivalence checks at every tested grid size:
32² through 4096² (up to 16,777,216 LUT nodes).

The results were mixed and noisy. Small tile sizes occasionally helped around
128²–1024², but no tile size showed a stable advantage across the full range.
At 4096², wavefront scheduling was substantially slower than row-major on this
host. Larger tiles were generally worse because of block-scheduling overhead
and disrupted sequential memory traversal.

This is a useful negative result: multidimensional representation does not
automatically improve CPU cache behaviour. For a simple north/west dependency
lattice, row-major traversal is a very strong baseline. A more complex fabric
needs evidence that its connectivity and reuse pattern justify tile scheduling.

## Limitations

- Single virtualised x86 host; not yet repeated on ARM.
- No hardware performance counters were available in this experiment, so cache
  misses and actual cache residency were not measured.
- LUT state is byte-addressed in this benchmark; it does not yet test packed
  FP4 descriptor storage in the hot loop.
- This is a combinational DAG benchmark, not a stateful or cyclic fabric.
- Timing results are exploratory, not portable performance claims.

## Next hypotheses

1. Compare row-major, Morton/Z-order storage, and cache-oblivious recursive
   traversal while preserving the exact circuit graph.
2. Test packed descriptors and bit-sliced/vector evaluation.
3. Build larger interconnected circuit motifs with fanout and shared
   intermediates, where fusion can eliminate real memory traffic.
4. Repeat on ARM and collect cache-miss counters where permitted.


## CI portability correction

The first GitHub Actions compile exposed that strict C11 builds require the POSIX feature-test macro before including headers to expose `clock_gettime` and `CLOCK_MONOTONIC`. `cache_layout_bench.c` now defines `_POSIX_C_SOURCE 200809L` before its includes. The initial workflow attempt therefore failed at benchmark compilation; the Python suite and native fabric C11 tests had already passed. A subsequent run is needed to confirm the corrected benchmark build on both Python matrix jobs.


## Representative paired timing sample

One exploratory run on the host above produced the following row-major /
8x8-wavefront ratios (values above 1 favour the tiled schedule):

| Grid | LUT nodes | Row-major / 8x8 wavefront |
|---|---:|---:|
| 256 x 256 | 65,536 | 1.10x |
| 512 x 512 | 262,144 | 1.16x |
| 1,024 x 1,024 | 1,048,576 | 1.24x |
| 4,096 x 4,096 | 16,777,216 | 0.50x |

The small-grid gains did not persist at the largest size. Repeated runs showed
some variation, so these are observations from one run, not stable performance
claims. The important result is the crossover: tile scheduling overhead and
memory traversal can overwhelm locality benefits as the grid grows.
