# MatrixFlow branching FP4 graph, preparation and amortization

Date: 2027-01-02
Branch: \`matrixflow-npu-heterogeneous-research-v1\`
Full x86_64 + aarch64 qualification: https://github.com/pirateal/MatrixFlow/actions/runs/53166190973

## Graph topology

The benchmark uses seven dependent four-bit ALU nodes with explicit fan-out and merge points:

\`\`\`text
                 ┌──> N0 ──┬──> N2 ──┐
Input A ─────────┤         │         ├──> N5 ──┐
                 │         └──> N4 ──┤         │
                 └──> N1 ──┬──> N3 ──┘         ├──> N6 (output)
                           └──> N4 ────────────┘
\`\`\`

More precisely: A feeds N0 and N1; N0 feeds N2 and N4; N1 feeds N3 and N4; N2 and N3 merge at N5; N4 and N5 merge at N6. Each node applies its own per-lane four-bit ADD modulo 16, XOR, AND or OR operation. The graph therefore exercises fan-out, multiple consumers and downstream merges rather than a linear chain.

## Three execution paths

1. **Scalar reference:** execute all seven nodes over byte-per-element arrays.
2. **Convert at every node:** pack each node's inputs, run the bit-sliced operation, unpack its output, and use those ordinary arrays at the next node.
3. **Resident bit-sliced:** pack A once, keep all node intermediates in bit planes, copy bit-plane references/data at fan-out and merge points, and unpack only the final output.

The per-lane B operands for the four leaf nodes and all node operation selectors are prepacked once as graph constants. The measured graph-preparation time includes this prepacking. The resident invocation time includes packing A, preparing node inputs from retained intermediates, executing all seven nodes and unpacking the final output. Scalar and conversion workspaces are allocated before timing. The conversion path performs its pack/unpack at every node.

Seven repetitions are measured and medians reported. Correctness compares every resident intermediate node against the scalar reference, every converted node against scalar, and the final outputs byte-for-byte.

## Results: 1,048,576 lanes

| Metric | x86_64 | aarch64 |
|---|---:|---:|
| Graph preparation / prepacking | 112.44 ms | 49.79 ms |
| Scalar graph invocation | 49.53 ms | 25.07 ms |
| Resident bit-sliced invocation (prep excluded) | 21.02 ms | 9.79 ms |
| Resident invocation speedup | 2.36x | 2.56x |
| Convert at every node | 265.93 ms | 115.62 ms |
| Total at 4 invocations: prep + resident executions | 196.51 ms | 88.95 ms |
| Scalar total at 4 invocations | 198.11 ms | 100.30 ms |
| Four-invocation speedup including preparation | 1.008x | 1.128x |
| Total speedup at 8 invocations including preparation | 1.41x | 1.57x |
| Total speedup at 16 invocations including preparation | 1.77x | 1.94x |
| Total speedup at 64 invocations including preparation | 2.17x | 2.37x |

At 65,536 and 262,144 lanes, the resident invocation was also about 2.4–2.8x faster than scalar, while converting at every node was about 4.5–5.6x slower than scalar. Including the one-time graph preparation, four repeated invocations were the first tested count to reach break-even or better on both architectures.

## Interpretation

The branching test preserves the earlier result under a more graph-like dependency pattern: intermediate values are useful when they stay in the bit-sliced representation and are reused by multiple consumers. Repacking and unpacking at every graph node is expensive.

The one-time preparation cost matters. A single invocation is slower if the graph must first prepack its constants. At the largest size, four invocations are approximately break-even on x86_64 and 1.13x faster on aarch64; eight invocations improve to about 1.4–1.6x. This is the more honest deployment model for a graph whose weights/constants persist across invocations.

## Scope and limitations

- Native CPU-only x86_64 and aarch64 GitHub runners.
- 65,536, 262,144 and 1,048,576 lanes.
- Seven graph nodes, fan-out and merge, seven different per-lane operation-selector arrays.
- Exact comparison of every node's output and final graph output.
- Prepacked B/op constants are static across repeated invocations. If those operands change on every invocation, their packing cost must be included each time.
- This is a software four-bit logic/ALU model, not IEEE FP4 floating point, not Qualcomm NPU execution, not physical 64-core hardware and not FPGA reconfiguration. Runner contention and cache state can affect timing.

## Next step

Introduce graph-level scheduling and lifetime analysis: identify when intermediate bit-plane storage can be reused, when branches can execute in parallel, and where fusion boundaries reduce copies without increasing peak working-set size. Then test multiple graph sizes and cache working sets, with preparation amortized over realistic invocation counts.
