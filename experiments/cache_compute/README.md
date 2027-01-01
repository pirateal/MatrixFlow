# MatrixFlow Cache Compute Engine (MCCE)

MCCE is a short, CPU-only experiment that compares four ways to execute the same packed-FP4 workload on the standard Ubuntu x86-64 and ARM64 GitHub-hosted runners.

It reuses the existing MatrixFlow runtime-selected FP4 lane kernels in `experiments/simd/`, the CPU feature detector in `experiments/runner_probe/`, and the cache working-set benchmark in `experiments/cache/`.

## Four strategies

All strategies execute the same three-stage operation for every packed input byte:

1. Independent FP4 lane addition: `A + B -> SUM, CARRY1`.
2. Bytewise transform: `MIXED = SUM XOR C`.
3. Independent FP4 lane addition: `MIXED + D -> OUT, CARRY2`.

Each packed byte holds two FP4 lanes. The two lane-add stages therefore perform four logical FP4 lane additions per input byte, plus one XOR stage. The scalar reference checks every output byte, including both carry flags.

- **A — Baseline flat:** three full-array passes, with no deliberate cache tiling.
- **B — Cache blocked:** the same three passes, each traversed through nested L3-, L2- and L1-sized chunks. This separates blocking from fusion.
- **C — Fused pipeline:** processes an L2-budgeted tile through all three stages before moving to the next tile, keeping intermediate values close to the executing core.
- **D — Multidimensional 4D lattice:** stores the same logical matrix in `[outer_row][outer_col][inner_row][inner_col]` order, with 32x32 byte cells, then applies the same fused pipeline to each cell. The logical values and arithmetic are unchanged; only the layout and traversal change.

## Cache-aware tile calculation

The benchmark inspects Linux sysfs cache information, including cache level, type, size, coherency line size and the reported shared-CPU list. For the first implementation, it uses the largest data/unified cache size found for each level in the visible CPU topology.

Each level's per-array budget is:

`tile_bytes = align_down((reported_cache_bytes * 0.5) / 9, 64)`

Nine array streams are accounted for in the conservative tile budget. The 50% factor leaves headroom for code, stack, OS activity and unrelated cache traffic. The tile budget is a planning hint, not a cache reservation or a guarantee of residency. If sysfs cache data is unavailable, conservative fallback values are recorded and flagged.

## Profiles and runtime

The default profiles are 256 KiB, 1 MiB, 4 MiB, 16 MiB and 64 MiB per input array. The maximum default nine-array allocation is approximately 576 MiB, well below the standard runner's reported 16 GB RAM. The workflow uses three timed repetitions and reports the median.

The experiment intentionally stays bounded: it does not attempt a 480 MiB per-array allocation simply because one prior VM reported a 480 MiB L3. That would create a multi-gigabyte working set and is not justified for this first validation. The 64 MiB profile already has a 576 MiB nine-array footprint and tests a working set that exceeds the previously observed 96 MiB ARM L3.

## Correctness and interpretation

- A runtime-selected scalar/AVX2/AVX-512/NEON/SVE FP4 backend is used consistently for all four strategies on a given worker.
- The existing exhaustive FP4 kernel test is run before MCCE.
- The existing three-representation native benchmark is also run and validated.
- MCCE checks every byte against a scalar reference and requires A/B/C/D intermediate and final checksums to match.
- Results are reported separately for x86-64 and AArch64. Do not treat their timings as a controlled vendor comparison unless CPU allocation, cache topology, frequency and VM contention are also controlled.
- Cache capacity is OS-visible virtual-machine information. It does not imply exclusive ownership of host cache, and cache contents are managed by the processor.
- Timing excludes allocation, initialization, checksum calculation and scalar verification. It includes the complete three-stage computation.

The benchmark does not use privileged performance counters. The existing `cache_workset_bench.c` remains a separate pointer-chase/scan diagnostic. MCCE complements it by measuring the actual MatrixFlow FP4 operation sequence.

## Run locally on Linux

```bash
cc -O3 -std=c11 -Wall -Wextra -Werror \
  -Iexperiments/runner_probe -Iexperiments/simd \
  experiments/runner_probe/matrixflow_cpu_features.c \
  experiments/simd/matrixflow_fp4_kernels.c \
  experiments/cache_compute/cache_compute_engine.c \
  -o cache_compute_engine

./cache_compute_engine --max-bytes 67108864 --repeats 3 > mcce-results.json
python experiments/cache_compute/validate_report.py mcce-results.json
```

On ARM64, the workflow also builds and links the existing SVE implementation from `experiments/simd/matrixflow_fp4_sve.c` when available. NEON remains the portable baseline.

## GitHub Actions validation

Workflow: `.github/workflows/matrixflow-cache-compute-engine.yml`

Stage 1 runs on both `ubuntu-latest` (x86-64) and `ubuntu-24.04-arm` (ARM64):
1. Run the existing exhaustive FP4 SIMD kernel tests.
2. Run and validate the existing three-architecture native benchmark.
3. Run the existing cache working-set benchmark.
4. Compile and run MCCE with three repetitions at all five working-set sizes.
5. Validate correctness, JSON schema, architecture and matching checksums.
6. Upload per-architecture inventories and benchmark results.

Stage 2 runs only after both architecture jobs pass and verifies that both MCCE reports are present and valid.

This is a bounded research/CI workload on free standard GitHub-hosted runners; it does not turn the runners into permanent or general-purpose compute services.

## Repeatability protocol

The benchmark accepts `--order-seed N`. It uses a deterministic xorshift shuffle to vary the execution order of A, B and C for each working-set profile. D is staged last because its separate 4D buffers would otherwise increase peak memory while both layouts are resident. The emitted `execution_order` records the actual order for every profile. All strategy result objects remain in canonical A/B/C/D order so downstream comparison tools are stable.

Workflow `.github/workflows/matrixflow-cache-compute-repeatability.yml` launches three independent fresh allocations for each architecture (six jobs total), with at most two jobs running concurrently. Different order seeds are used per replicate. The aggregation job requires all six reports, verifies identical checksums across all allocations and reports per-architecture speedup distributions for B, C and D relative to A.

Treat three allocations as an initial repeatability sample. A strategy is not promoted to a universal default from one or two good allocations; correlate timings with each allocation's CPU model, cache topology and selected SIMD backend.


## HyperCloud repeatability campaign

The isolated HyperCloud virtualization branch also runs a six-allocation repeatability campaign using the same MCCE implementation:

- Workflow: `.github/workflows/matrixflow-hypercloud-mcce-repeatability.yml`
- Three independent x86-64 and three independent ARM64 allocations.
- Randomized strategy order, three timed repetitions per profile, and cross-allocation checksum validation.
- The aggregate report summarizes per-architecture speedup distributions; it does not pool x86-64 and ARM64 timings.
