# MatrixFlow Conway Life — Parallel CPU and Partition-Halo Milestone

**Status:** code committed; automated validation queued/pending. Do not treat GitHub Actions as passed until its run reports success.  
**Branch:** \`matrixflow-cache-hunter-v1\`.

## Added second-stage executable

Source: \`experiments/conway_life/conway_parallel_partition.cpp\`.

### Intra-CPU parallel packed kernel

The packed 64-bit Conway bit-plane kernel now has a row-partitioned execution path. Threads own disjoint output row ranges and read only the immutable previous generation. The benchmark compares 1, 2 and 4 threads on identical seeded worlds and checks that the complete packed output is exactly the same.

This is a first threading baseline. It creates worker threads for each generation; a persistent thread pool should be considered later if thread startup is material at small board sizes.

### Four-partition halo simulator

The same executable includes a logical 2 × 2 decomposition. Each partition:

1. Copies its owned rectangle plus a one-cell halo from the immutable global generation.
2. Uses toroidal wrap only at the global board boundary.
3. Calculates only its owned interior.
4. Writes its non-overlapping interior into the next global generation.

This is a **single-process partition/halo simulation**, not yet a distributed multi-host transport test. It deliberately isolates partition indexing, diagonal neighbour handling and generation semantics before TCP/relay is introduced.

### Required exactness tests

- 1-thread, 2-thread and 4-thread packed output equality across eight generations.
- Glider crossing a vertical partition seam.
- Glider crossing a horizontal partition seam.
- Glider crossing the four-way partition corner.
- Sparse seeded and dense seeded worlds.
- Every partitioned generation compared cell-for-cell with the monolithic scalar implementation.

The quick benchmark also reports 1/2/4-thread packed cell updates per second and requires exact output equality.

## Reproduction

\`\`\`bash
g++ -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -pthread \\
  experiments/conway_life/conway_parallel_partition.cpp -o conway_parallel_partition

./conway_parallel_partition --self-test
./conway_parallel_partition --quick
./conway_parallel_partition --benchmark
\`\`\`

The single-CPU GitHub Actions workflow compiles both the original scalar/packed program and this new parallel/partition executable, runs both quick suites and saves their logs as an artifact.

## Interpretation

- Thread scaling tells us whether the local kernel can use more cores on one host.
- Seam/corner equality proves the partition halo logic is correct for one generation at a time.
- Neither result proves network scaling. A real four-host test still needs authenticated live halo transfer, message accounting, synchronization and end-to-end generation timings.
- The current packed implementation models Conway's binary state. An FP4 16-state cellular automaton remains a separate future workload, not a substitute for the binary baseline.

## Next gate

Do not acquire a 20-runner cohort yet. First obtain a successful CI run for this code, then run a live four-worker test over the existing authenticated MatrixFlow communication path. Only after four-worker correctness and throughput are measured should the 20-worker 4 × 5 configuration be attempted.

See also \`docs/MATRIXFLOW_CONWAY_20_CPU_CELLULAR_AUTOMATA_PLAN.md\`.
