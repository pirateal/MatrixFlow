# MatrixFlow Cache-Resident FP4 Logic

**Status:** first bounded CPU-cache microbenchmark added; CI measurements are runner-specific software results, not clock-free hardware results.

## Idea

Treat the CPU cache as a fast, bounded working medium for a compiled MatrixFlow logic structure. The first experiment implements a four-axis FP4 decision function in two equivalent forms:

1. **Direct logic:** evaluate the nonlinear FP4 transforms and cross-axis mixing for each input.
2. **Truth-table circuit:** precompute all 16^4 input combinations into a 16-bit output table, then execute each decision as an indexed cache lookup.

The table contains 65,536 entries × 2 bytes = 128 KiB. Smaller power-of-two prefixes (4, 16, 32, 64 and 128 KiB) are tested separately to observe working-set effects. Every table entry is verified against the direct function before timing begins.

## Measurements

The program reports best-of-three elapsed time, operations/second and nanoseconds/operation for each mode and working-set size. The benchmark uses a deterministic xorshift input stream, a volatile checksum to prevent dead-code elimination, and CLOCK_MONOTONIC for elapsed time.

The runner's CPU model and cache topology are not yet recorded in this first benchmark. Results must be interpreted against the actual GitHub runner, not transferred to the user's desktop. Hardware performance counters are also not collected, so cache residency is inferred from working-set size and must not be claimed as proven. Next revision should add CPU/cache inventory, optional Linux perf counters, pinning where permitted, and cold-vs-warm passes.

## What this does and does not prove

- It is a real compiled CPU execution test and all 65,536 truth-table outputs are checked.
- The lookup table is a software representation of a logic function that can be kept in a CPU cache when the cache hierarchy and competing workload permit.
- The CPU, its instruction execution, and cache access remain clocked. This is not an FPGA implemented inside SRAM cache.
- A lookup table may be faster or slower than direct arithmetic depending on cache level, memory latency, branch/code generation, and input locality. Measurements decide; no speedup is assumed.
- A software LUT is not the same as an asynchronous physical circuit. The RTL branch tests that separately.

## Run

gcc -O3 -march=native -std=c11 -Wall -Wextra -Werror experiments/cache_logic/fp4_cache_circuit.c -o fp4_cache_circuit

./fp4_cache_circuit

CI: .github/workflows/matrixflow-cache-resident-logic.yml
