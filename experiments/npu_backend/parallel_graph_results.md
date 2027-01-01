# MatrixFlow parallel graph branches and persistent worker-pool benchmark

Date: 2027-01-02
Branch: \`matrixflow-npu-heterogeneous-research-v1\`
CPU-only x86_64 + aarch64 qualification: https://github.com/pirateal/MatrixFlow/actions/runs/53168151152

## Experiment

The seven-node graph has four dependency levels:

\`\`\`text
Level 0: N0, N1
Level 1: N2, N3, N4
Level 2: N5
Level 3: N6
\`\`\`

Three execution paths are compared:
1. Compact sequential scheduler: three reusable tile slots.
2. Level-scheduled parallel path: separate storage for all seven node outputs; create and join pthreads for each multi-node level.
3. Persistent three-worker pool: separate seven-node output storage; worker threads are created once per graph size, then receive per-level tasks through a mutex/condition-variable dispatch barrier. Thread initialization is reported separately; dispatch and synchronization remain inside the invocation timing.

A full-storage sequential level-order path is also measured as a control. Seven repetitions are taken and medians reported. Every output node from both parallel paths is compared byte-for-byte with the scalar reference. Final checksums match.

## Results at 1,048,576 lanes

| Metric | x86_64 | aarch64 |
|---|---:|---:|
| Compact 3-slot sequential | 19.01 ms | 11.75 ms |
| Full-storage 7-slot sequential | 18.99 ms | 11.07 ms |
| Per-level pthread create/join | 18.99 ms | 10.62 ms |
| Persistent 3-worker pool | 18.97 ms | 11.00 ms |
| Persistent pool initialization | 0.151 ms | 0.157 ms |
| Persistent pool vs compact sequential | 1.002x | 1.069x |
| Per-level pthread vs full-storage sequential | 1.000x | 1.043x |

The persistent pool improves the ARM runner by about 6.9% over compact sequential at the largest tested size, but is effectively neutral on x86_64 (about 0.2%). At 65,536 lanes the persistent pool is slower on both architectures. At 262,144 lanes it is approximately 1.4% faster than compact sequential on ARM but about 1.5% slower on x86_64.

## Storage trade-off

The compact path uses three node slots; both parallel paths retain seven independent node outputs so branches can execute concurrently.

At 1,048,576 lanes:
- Compact: 5.51 MB.
- Parallel: 12.85 MB.
- Parallel path requires 2.33x the intermediate storage (an additional 7.34 MB).

The slight ARM speedup at the largest size therefore trades a substantial working-set increase for a modest latency reduction. The x86_64 result does not justify that increase.

## Thread creation versus persistent workers

Creating threads for each level was slower than sequential execution on small graphs and did not produce a reliable gain at the largest size. The persistent pool reduced this overhead, but it still did not materially improve x86_64 throughput. On ARM64, the persistent pool produced a modest improvement only once the graph reached one million lanes.

The worker-pool initialization cost is small relative to a large invocation, but should be included when the pool is short-lived. A persistent process can amortize it across many graph executions.

## Decision

Do not make parallel branch execution the default. Keep the compact three-slot sequential scheduler as the baseline because it is consistently fast and uses 57.14% less intermediate storage than the seven-slot graph.

A future adaptive policy may enable parallel branches only when:
- the graph is large enough to amortize synchronization;
- the target CPU has spare execution capacity;
- the extra working set fits the intended cache/memory budget;
- measured benefit exceeds a configurable threshold.

The next useful experiment is a persistent pool with tile-level work splitting and a cache-aware task-size threshold, plus repeated-invocation amortization. This may provide parallelism within large nodes while preserving more of the compact graph's memory advantage. Avoid assuming that node-level branch parallelism alone will scale.
