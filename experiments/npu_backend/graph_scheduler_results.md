# MatrixFlow DAG scheduler and bit-plane lifetime reuse

Date: 2027-01-02
Branch: \`matrixflow-npu-heterogeneous-research-v1\`
CPU-only x86_64 + aarch64 qualification: https://github.com/pirateal/MatrixFlow/actions/runs/53167419246

## Scheduler

Added \`experiments/npu_backend/test_fp4_graph_scheduler.c\`. It constructs a dependency DAG, chooses a topological execution order, computes each node's last-use position, allocates bit-plane storage slots, and releases/reuses slots as soon as values are dead.

The schedule heuristic materializes independent roots first, then prefers ready join nodes with more existing parents. For this seven-node graph it chooses:

\`\`\`text
N0 -> N1 -> N4 -> N2 -> N3 -> N5 -> N6
\`\`\`

This ordering exposes the shared branch node N4 before consuming the single-parent branches N2 and N3. The allocator also supports in-place slot recycling: when an input's last consumer executes, its output slot may be reused after both operands have been copied into the tile's input planes. This is safe because the tile's \`a\`/\`b\` planes are separate from its \`out\` planes.

The scheduler reports the maximum ready frontier (three nodes for this DAG). This is potential concurrency only: the current measured execution is deliberately sequential, so that storage-lifetime behaviour can be isolated from thread scheduling overhead.

## Correctness

- CPU-only native builds on x86_64 and aarch64.
- Every scheduled node is unpacked and compared against the scalar reference immediately after production, before its storage slot can be reused.
- Final output and checksum also match.
- All existing backend, fused-ALU, bit-sliced fabric, end-to-end, pipeline and branching-graph checks ran in the same workflow.
- Full workflow: [run 53167419246](https://github.com/pirateal/MatrixFlow/actions/runs/53167419246).

## Results at 1,048,576 lanes

| Metric | x86_64 | aarch64 |
|---|---:|---:|
| Naive storage (7 slots) | 12.85 MB | 12.85 MB |
| Scheduled storage (3 slots) | 5.51 MB | 5.51 MB |
| Working-set reduction | **57.14%** | **57.14%** |
| Graph preparation / constant packing | 112.96 ms | 49.79 ms |
| Scalar invocation | 45.89 ms | 24.76 ms |
| Scheduled resident invocation | 18.96 ms | 10.23 ms |
| Resident speedup (preparation excluded) | **2.42x** | **2.42x** |

At 65,536 and 262,144 lanes, exact results also passed. The scheduled resident implementation measured approximately 2.42–2.48x faster than scalar on these runners.

## Interpretation

The scheduler reduced the seven-node graph's intermediate storage from seven full node buffers to three reusable buffers, a 57.14% reduction. It preserved the resident representation and approximately 2.4x invocation speedup on both tested architectures.

This is a meaningful improvement in memory footprint, but not yet a parallel execution result. The reported speedups exclude graph preparation and do not imply that the same ratio will hold on other CPUs or cache configurations. The benchmark includes tile input-plane staging, all seven node operations, and final output unpacking. The separate graph preparation time is shown explicitly.

## Next experiment: parallel branch execution

The ready frontier reaches three nodes. The next experiment should execute independent nodes concurrently and compare:
- sequential scheduled graph;
- level-scheduled graph with independent nodes dispatched to worker threads;
- peak memory increase needed to keep simultaneously executing branches independent;
- thread creation/synchronization cost versus persistent worker-pool cost.

Correctness must continue checking every node, and performance must include dispatch overhead. The memory-saving sequential schedule remains the baseline.
