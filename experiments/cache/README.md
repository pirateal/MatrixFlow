# MatrixFlow cache working-set experiment

This is a compact baseline for the CPU memory hierarchy. It is deliberately separate from the MatrixFlow ISA-throughput benchmark.

## Measurements

For each working-set size from 4 KiB through 16 MiB, the benchmark runs:

- A dependent pointer chase through a nonlinear, full-cycle permutation of the array, reporting median nanoseconds per load. Each load address depends on the previous load, limiting memory-level parallelism. The permutation is built from reversible xor-left-shift operations and odd multipliers; the benchmark verifies that exactly one traversal visits a full cycle and returns to its starting node.
- A sequential scan over the same array, reporting median decimal GB/s. The scan reads a fixed 16 MiB per repetition for every profile.

There are three repetitions per profile. The program uses CLOCK_MONOTONIC, an aligned allocation and a deterministic nonlinear full-cycle index permutation with an explicit cycle-integrity check. Profiles are powers of two and use one 32-bit index per node.

## Run

Compile with: cc -O3 -std=c11 -Wall -Wextra -Werror cache_workset_bench.c -o cache_workset_bench

Run with: ./cache_workset_bench --accesses 250000 --repeats 3 > cache-results.json

Validate with: python validate_cache_results.py cache-results.json

## Interpretation

- The reported working-set size is the single index-array size, not an assertion that it is resident in a particular cache.
- A rise in dependent-load latency as size grows can indicate a cache-level boundary, but virtualization, prefetching, host contention, frequency scaling and memory placement affect the curve.
- Sequential GB/s is measured at the guest-visible interface and is not a DRAM-only measurement.
- This is a short exploratory profile; repeat it under controlled conditions before publishing a hardware ranking.
- The benchmark needs no GPU, special CPU instructions or privileged performance counters.

The main MatrixFlow Linux x86-64 and ARM64 workflow runs this test on the same workers as the native ISA benchmarks and uploads one JSON artifact per architecture.
