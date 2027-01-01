# MatrixFlow cache-thresholded tile-parallel graph execution

Date: 2027-01-02
Branch: \`matrixflow-npu-heterogeneous-research-v1\`
CPU-only x86_64 + aarch64 qualification: https://github.com/pirateal/MatrixFlow/actions/runs/53168584553

## Experiment

Added \`experiments/npu_backend/test_fp4_graph_tile_pool.c\`. Unlike node-level parallelism, this version keeps the compact three-slot graph schedule and divides each node's tile range among a persistent three-worker pool.

Each worker stages its own tile's A/B input planes and runs the bit-sliced ALU for that tile. Workers own disjoint tile ranges, so they can safely write different tiles in the same destination slot. A barrier separates graph nodes so dependent operations only begin after all tiles of the previous node are complete.

The dispatch threshold is 2,048 tiles (131,072 logical lanes). Smaller inputs use the sequential tile loop to avoid dispatch overhead. The worker pool is initialized once per graph size and reused across all repetitions. Pool initialization is measured separately; per-invocation timing includes dispatch and synchronization.

The test compares the final output and validates every intermediate node against the scalar reference before its slot is reused. All results passed on x86_64 and aarch64.

## Results

| Lanes | ARM64 compact sequential | ARM64 tile pool | ARM64 speedup | x86_64 compact sequential | x86_64 tile pool | x86_64 speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 65,536 | 0.644 ms | 0.637 ms | 1.011x | 0.995 ms | 1.008 ms | 0.987x |
| 262,144 | 2.590 ms | 2.509 ms | 1.032x | 3.998 ms | 3.989 ms | 1.002x |
| 1,048,576 | 10.603 ms | 9.566 ms | **1.108x** | 16.017 ms | 15.378 ms | **1.042x** |

Pool initialization was approximately 0.12–0.16 ms per test size. At one million lanes, including that one-time initialization in a single invocation still leaves approximately 1.09x speedup on ARM64 and 1.03x on x86_64. Repeated invocations amortize the initialization cost further.

## Memory footprint

The sequential and tile-parallel implementations both retain the same three-slot compact graph layout:
- 65,536 lanes: 344,064 bytes.
- 262,144 lanes: 1,376,256 bytes.
- 1,048,576 lanes: 5,505,024 bytes.

No seven-slot intermediate expansion is required. This preserves the 57.14% storage reduction already measured by the graph lifetime scheduler.

## Interpretation

Tile-level parallelism is more promising than executing whole branches concurrently. It preserves the compact memory layout and gives a measurable improvement at larger sizes: about 10.8% on ARM64 and 4.2% on x86_64 at one million lanes.

At 65,536 lanes, the threshold correctly avoids dispatch. At 262,144 lanes, the improvement is small. The largest workload benefits most, suggesting that a cache-aware task-size threshold is important. These results are runner-specific and should not be generalized to every CPU without additional cache and core-count sweeps.

## Current decision and next work

Keep the three-slot sequential scheduler as the fallback and use tile-parallel execution only above a measured workload threshold. Next, sweep tile chunk sizes and worker counts (1, 2, 3, 4), measure per-node staging versus ALU time, and test whether a persistent pool can adapt to the actual cache capacity and available cores. Include pool startup and repeated-invocation amortization in the policy.


## Worker-count and tile-chunk sweep (2027-01-02)

Added compile-time sweep controls to `test_fp4_graph_tile_pool.c` and CI coverage for worker counts 1–4 and cyclic static tile chunks of 64, 128, 256, 512, 1,024 and 2,048 tiles. Each configuration uses a persistent pool, validates every intermediate graph node and final output against the scalar reference, and reports median timings over seven repetitions. The full CPU-only workflow passed on both architectures: [GitHub Actions run 53169736906](https://github.com/pirateal/MatrixFlow/actions/runs/53169736906).

### Worker-count sweep

At 1,048,576 lanes, speedup over the compact sequential three-slot graph was:

| Workers | ARM64 | x86_64 |
|---:|---:|---:|
| 1 | 1.013x | **1.089x** |
| 2 | 1.052x | 1.028x |
| 3 | **1.088x** | 1.077x |
| 4 | 1.070x | 1.075x |

At 262,144 lanes, gains were small or negative on x86_64 and modest on ARM64. This indicates the optimum is architecture- and workload-dependent; more workers do not monotonically improve throughput. The one-worker result is also a useful control for separating thread-pool dispatch/partition overhead from actual parallel benefit.

### Tile-chunk sweep (three workers)

At 1,048,576 lanes:

| Chunk size (64-lane tiles) | ARM64 | x86_64 |
|---:|---:|---:|
| 64 | 1.053x | 1.050x |
| 128 | 1.089x | 1.062x |
| 256 | **1.103x** | **1.073x** |
| 512 | 1.082x | 1.055x |
| 1,024 | 1.070x | 1.057x |
| 2,048 | 1.069x | 1.069x |

Chunk 256 was strongest on ARM64; x86_64 differences among 256–2,048 were small. At smaller input sizes, parallel dispatch and synchronization commonly erased the benefit. The best configuration is therefore not a universal constant.

### Interpretation and next decision

- Keep compact sequential execution as the safe default for small graphs.
- Treat worker count and chunk size as measured runtime policy parameters, not fixed hardware truths.
- For this runner pair, three workers with a 256-tile chunk is a reasonable provisional ARM64 setting. x86_64 showed little advantage from additional workers; a one-worker pool was competitive and should be compared against a direct sequential path before adoption.
- These are preliminary single-runner sweeps. CI noise and CPU frequency variation are visible, so repeat the best candidates in separate workflow runs before hard-coding an adaptive policy.
- The graph still uses the same compact three-slot working set (5,505,024 bytes at 1,048,576 lanes); the sweep changes scheduling only, not intermediate storage.


### Repeatability check and measurement correction

A second fully labeled run, including the corrected worker/chunk fields in every JSON record, passed on both architectures: [GitHub Actions run 53170075875](https://github.com/pirateal/MatrixFlow/actions/runs/53170075875). It confirms correctness and narrows the performance conclusion:

| Architecture | Workers 1 | Workers 2 | Workers 3 | Workers 4 |
|---|---:|---:|---:|---:|
| ARM64, 1M lanes | 1.013x | 1.052x | **1.088x** | 1.070x |
| x86_64, 1M lanes | 1.017x | 1.017x | **1.035x** | 1.031x |

With three workers, the repeated chunk sweep was nearly flat:
- ARM64: 256 tiles 1.082x, 512 tiles 1.082x, 1,024 tiles 1.081x, 2,048 tiles 1.084x.
- x86_64: 256 tiles 1.034x, 512 tiles 1.041x, 1,024 tiles 1.037x, 2,048 tiles 1.039x.

The first sweep had wider variation and suggested different apparent winners. The repeat shows that chunk-size differences are within a narrow band and should not be over-interpreted. Three workers remains the best measured choice in this repeat, but the gain is modest (about 3.5% x86_64 and 8.8% ARM64). At 65,536 lanes, pool dispatch remains slower than sequential; at 262,144 lanes the result is close to break-even. Keep sequential as default until a runtime policy can amortize setup and dispatch reliably.

A compile-time reporting-format defect was caught in a follow-up strict build and fixed before this repeat run. The earlier successful sweep run (53169736906) validated the compute configurations, but its JSON header still printed the default worker label; the repeat run records the actual compile-time worker and chunk values explicitly. No computation mismatch was observed.


## Conservative size threshold and crossover test (2027-01-02)

Based on the repeat sweeps, raised the sequential-to-parallel threshold from 2,048 to 8,192 tiles and added a 524,288-lane test (exactly 8,192 64-lane tiles). The workflow passed on both architectures: [run 53170305760](https://github.com/pirateal/MatrixFlow/actions/runs/53170305760).

With three workers and a 256-tile chunk, the new threshold keeps 65,536 and 262,144 lanes on the sequential path, and dispatches the pool at 524,288 lanes and above.

| Lanes | Tiles | ARM64 speedup | x86_64 speedup |
|---:|---:|---:|---:|
| 65,536 | 1,024 | 1.008x | 0.986x |
| 262,144 | 4,096 | 1.034x | 1.009x |
| 524,288 | 8,192 | **1.096x** | 1.016x |
| 1,048,576 | 16,384 | **1.109x** | 1.014x |

This is a conservative size gate, not proof of a universal cache boundary. ARM64 sees a useful gain at 8,192 tiles; x86_64 sees only about 1–2%, which is close enough to measurement noise that a calibrated runtime should be allowed to keep sequential execution on that architecture. The current benchmark pool is still created before each case and initialization is reported separately; a production runtime should create/reuse workers lazily and amortize startup across graph invocations.

The current policy remains provisional:
- Always retain a sequential exact path.
- Do not dispatch below 8,192 tiles by default.
- At or above that size, enable parallelism only when runtime calibration on the current CPU shows a stable benefit.
- Preserve the three-slot graph memory layout.

The next step is to implement the calibrated runtime policy and compare it against these fixed configurations over repeated invocations. No Qualcomm accelerator has been exercised.
