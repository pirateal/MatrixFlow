# MatrixFlow Conway Life — Single-CPU Implementation

**Status:** native prototype implemented; local compile, correctness and benchmark completed. GitHub Actions validation is configured but must complete before this is called CI-verified.  
**Branch:** \`matrixflow-cache-hunter-v1\`.

## Implementation

Source: \`experiments/conway_life/conway_life.cpp\`

The prototype contains two independent update paths:

1. A straightforward byte-per-cell scalar Conway implementation, used as the correctness reference.
2. A packed binary implementation storing 64 cells in each \`uint64_t\`. The kernel constructs the eight neighbour masks and uses four bit-sliced count planes to identify cells with exactly two or three living neighbours.

The board uses toroidal boundaries: rows and columns wrap around. Packed rows must have a width divisible by 64. Current and next generations use separate buffers; cells are never updated in place.

## Correctness checks

The executable validates:

- A 2 × 2 block remains unchanged for eight generations.
- A blinker returns to its original state after two generations.
- A glider moves one cell diagonally after four generations.
- Packed and scalar states are identical after every checked glider generation.
- Seeded random boards (64 × 64, 128 × 96 and 256 × 64) remain exactly equal for 12 generations.
- Horizontal toroidal wrapping across the 64-bit word boundary is handled correctly.

The quick benchmark additionally compares final full-board digests after running the scalar and packed kernels from the same seeded input.

## Reproduction

Compile on Linux with GCC or another C++20 compiler:

\`\`\`bash
g++ -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic \\
  experiments/conway_life/conway_life.cpp -o conway_life
\`\`\`

Run correctness only:

\`\`\`bash
./conway_life --self-test
\`\`\`

Run the short correctness suite and quick benchmark:

\`\`\`bash
./conway_life --quick
\`\`\`

Run larger single-process benchmarks:

\`\`\`bash
./conway_life --benchmark
\`\`\`

The benchmark uses a fixed random seed, measures complete generations, reports million cell updates per second and requires the final scalar and packed board digests to match.

## First local benchmark

The source was compiled with GCC 14.2.0 and \`-O3 -march=native\` in a development container reporting **Intel Xeon Platinum 8573C**. This is not the target Intel Xeon 6975P-C runner cohort. The test was single-process and single-threaded.

| Board | Generations | Scalar M cell updates/s | Packed M cell updates/s | Speedup | Digest |
|---|---:|---:|---:|---:|---|
| 256 × 256 | 8 | 87.187 | 5,592.644 | 64.15× | Exact |
| 512 × 512 | 8 | 87.936 | 5,860.750 | 66.65× | Exact |
| 1,024 × 1,024 | 8 | 94.027 | 6,331.206 | 67.33× | Exact |
| 2,048 × 2,048 | 8 | 82.192 | 5,818.638 | 70.79× | Exact |

These are measurements of this prototype on that development environment, not a prediction of distributed speedup. The large apparent per-cell gain comes in part from evaluating 64 binary cells per machine-word bit operation. It does not mean the CPU executes 70 times more instructions or that 20 workers will scale linearly.

## Current scope and limitations

- The first prototype is a **binary packed-bit baseline**, not yet an FP4 implementation.
- It is single-threaded and single-process.
- It has no multi-worker partitioning, halo transport or fault recovery.
- The scalar and packed reference boards use toroidal boundaries. Fixed-dead outer boundaries are not implemented.
- The bit-sliced neighbour count is exact for Conway's 0/1 state.
- The local benchmark is not a 6975P-C cache benchmark; that requires a fresh runner acquisition and the dedicated target workflow.

## Next engineering steps

1. Run the committed source in GitHub Actions and inspect the compiler/test artifact.
2. Add 1/2/4-thread intra-runner tile scheduling and measure scaling.
3. Add a partition simulator with one-cell halos; verify edge and four-way corner cases against the monolithic scalar reference.
4. Run four live workers over authenticated transport; measure message latency and boundary bytes per generation.
5. Add the FP4 and 16-state automaton as a separate kernel family, preserving the binary implementation as the Conway baseline.
6. Only after four-worker correctness passes, reacquire the exact 6975P-C cohort for a 20-worker 4 × 5 run.

## Related design

See \`docs/MATRIXFLOW_CONWAY_20_CPU_CELLULAR_AUTOMATA_PLAN.md\` for the full distributed test programme, temporal blocking, topology comparisons and scale tests.
