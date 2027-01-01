# MSBG Particle-to-Block Index Layout Lab

Date: 2027-01-01

## Why this experiment exists

The verified MSBG run processes 66,765,241 particles. Its bunny demo spends roughly 53–70 seconds in particle splatting, while the five mean-curvature PDE iterations take roughly 0.02–0.03 seconds. The upstream `src/msbg_demo.cpp` builds per-block particle linked lists using atomic head exchanges, then traverses active blocks in an eight-colour scheme.

This makes particle-to-block indexing the first useful data-structure target. This lab compares three indexing layouts:

1. **Atomic linked lists** — an MSBG-inspired baseline: one atomic head per block and one 32-bit next pointer per particle.
2. **Thread-local block vectors** — each worker appends particle indices to private per-block vectors, then merges into block-major storage.
3. **Count/prefix-sum/scatter (CSR-like)** — per-thread block counts, prefix offsets, then contiguous block-major particle-index ranges.

## Workload and limits

The benchmark defaults to the verified baseline cardinalities:
- 66,765,241 particles;
- 4,096 possible blocks;
- 477 active block slots;
- four OpenMP threads.

The synthetic particle-to-block assignment is deterministic and uniform over 477 active slots. This reproduces the measured cardinalities and stresses the indexing data structures, but **does not reproduce MSBG's exact geometric particle distribution or its voxel splat kernel**. The benchmark reports construction times and validates per-block membership counts. It is not a replacement implementation of MSBG and does not claim a speedup to the full demo.

Memory layout under test:
- Input assignment array uses 16-bit active-block slots (477 values fit in 9 bits; 16-bit storage is used for a simple baseline).
- Linked-list representation uses a 32-bit next index per particle plus block heads.
- Vector and CSR representations store one 32-bit particle index per particle, plus their respective metadata.

## Run

The GitHub Actions workflow builds and runs the upstream MSBG demo, then compiles and runs this benchmark on each of four Ubuntu 24.04 runners. Each artifact includes the benchmark log and GNU `time -v` resource report.

Local build:
```bash
g++ -O3 -march=native -std=c++17 -fopenmp \
  experiments/scientific/msbg/particle_index_bench.cpp \
  -o particle_index_bench
OMP_NUM_THREADS=4 ./particle_index_bench 66765241 4096 477 4
```

## Correctness checks

Every strategy must:
- account for all 66,765,241 particle indices exactly once;
- report the expected count for every active block slot;
- pass the total-count and per-block-count checks.

The benchmark does not yet compare particle order or reconstructed voxel values. Those require an instrumented upstream MSBG run that exports the real particle-to-block mapping and a reference voxel field.

## Next steps

1. Inspect results and memory use on all four CPU runner types.
2. Add a skewed occupancy mode to test hot-block contention and nonuniform particle distributions.
3. If CSR or thread-local construction wins, instrument a separate MSBG fork/patch to feed the real particle mapping through the candidate layout.
4. Compare the resulting voxel field against upstream MSBG (exact integer density or explicitly bounded numeric tolerance).
5. Only after correctness is established, explore FP4 as compact local routing/control metadata. Do not encode global block identities directly into four bits: the measured workload has 477 active blocks.
6. Evaluate cache-blocked processing and spatial partitioning across MatrixFlow workers as separate experiments.

## Status

Harness and workflow added. Performance conclusions are pending completed runner artifacts. The original MSBG baseline branch remains unchanged; this work is on `matrixflow-msbg-particle-index-cache-lab-v1`.
