# MatrixFlow Conway Life — Parallel CPU and Partition-Halo Milestone

**Status:** code committed; automated validation queued/pending. Do not treat GitHub Actions as passed until its run reports success.  
**Branch:** \`matrixflow-cache-hunter-v1\`.

## Added second-stage executable

Source: \`experiments/conway_life/conway_parallel_partition.cpp\`.

### Intra-CPU parallel packed kernel

The packed 64-bit Conway bit-plane kernel now has a row-partitioned execution path. Threads own disjoint output row ranges and read only the immutable previous generation. The benchmark compares 1, 2 and 4 threads on identical seeded worlds and checks that the complete packed output is exactly the same.

The first threaded implementation created and joined OS threads for every generation; that made the original quick timing too short to interpret. The current implementation replaces that path with a persistent row-worker pool: workers are created once per benchmark configuration, own fixed disjoint row ranges, read the immutable previous generation, write separate output rows, and rendezvous at a generation barrier. The one-thread reference runs inline without a background thread.

The benchmark now performs two untimed warm-up generations, then repeated timed samples. The quick profile uses an 8,192 × 8,192 board, eight measured generations and three samples; the full profile uses a 16,384 × 16,384 board, sixteen measured generations and five samples. It reports median, minimum and maximum elapsed time, throughput and speedup, and verifies every sample against the one-thread reference. These are benchmark settings, not measured performance claims.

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


## 2026-12-27 GitHub Actions validation

The threaded/partition source passed GitHub Actions validation in [run #52115047713](https://github.com/pirateal/MatrixFlow/actions/runs/52115047713). The CI log reports:

- All original scalar/packed correctness tests passed.
- All 1-thread, 2-thread and 4-thread exact-equivalence checks passed.
- Vertical seam, horizontal seam, four-way corner, sparse seeded and dense seeded partition comparisons passed.

The first 512 × 512, three-generation thread timing was:

| Threads | Measured rate | Time |
|---:|---:|---:|
| 1 | 8,580.163 M cell updates/s | 0.000 s (rounded) |
| 2 | 2,972.997 M cell updates/s | 0.000 s (rounded) |
| 4 | 2,651.285 M cell updates/s | 0.000 s (rounded) |

**Interpretation:** this is not evidence of useful thread scaling. The quick workload is too short, the output rounds elapsed time to three decimal places, and the current implementation creates and joins worker threads on every generation. Thread startup and synchronization dominate this tiny test. Keep the exactness result, but do not publish these figures as stable throughput or claim multicore speedup.

Next benchmark improvement: use a persistent worker pool (or otherwise amortize thread creation), longer timed runs, warm-up iterations, repeated samples and median/tail reporting. Include the 1-thread result from the same input as the reference for every configuration.



## 2026-12-27 persistent worker pool update

Commit: [f442301](https://github.com/pirateal/MatrixFlow/commit/f44230115bd640c0ef53adec193df542cb77aa76).

- Replaced per-generation thread creation with a persistent row-worker pool and a generation-completion barrier.
- Expanded equivalence tests to compare persistent 1-thread, 2-thread and 4-thread outputs for eight generations.
- Reworked timings to use warm-up, repeated samples and median/minimum/maximum reporting on larger boards.
- The new C++ CI run [#52117584904](https://github.com/pirateal/MatrixFlow/actions/runs/52117584904) is queued. No new benchmark measurements are available yet.
- The four-host halo workflow did not reach relay discovery success: local verification and rendezvous bootstrap passed, but worker D exhausted its 120-poll URL-discovery loop because the gateway job never started. Workers A/B/C and the gateway remained queued. The worker log confirms no OIDC token request or halo exchange occurred. No cross-runner halo exchange has been verified.

Do not claim multicore speedup or distributed speedup until the relevant jobs complete and exactness plus timings are recorded.


The Actions queue currently contains multiple pending MatrixFlow workloads (including the Conway benchmark, the Conway four-worker workflow, and other runner-acquisition / distributed-inference workflows). The current evidence is consistent with runner scheduling contention. Keep this separate from application-level transport correctness: the experiment has not yet exercised MFC1 between four hosts.
