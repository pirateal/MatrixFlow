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
