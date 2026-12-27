# MatrixFlow MF-DRP 2D Lattice Graph Runtime v1

## Purpose

This is the first executable graph-description and scheduling layer for the MatrixFlow Distributed Reconfigurable Processor. It moves the prototype beyond a fixed matrix operation: a graph file describes typed tensor inputs, operator nodes and dependencies. The runtime constructs a valid execution order and runs the graph with a portable scalar backend, with a hybrid AVX2 path for selected nibble-wise operators.

It is an interpreter plus a dependency scheduler, not yet a native-code compiler or a physical FPGA configuration.

## Files

- \`experiments/mf_drp/mf_drp_graph.cpp\`: parser, dependency scheduler, scalar operators and reference tests.
- \`experiments/mf_drp/graphs/demo.mfg\`: executable 2D graph example.
- \`experiments/mf_drp/mf_drp.cpp\`: existing distributed INT4 matrix tile and exact reduction reference.

## Graph description

A graph begins with \`MFLATTICE 1\`. Input tensors are declared with a name, row count, column count and deterministic test-data seed:

\`\`\`text
MFLATTICE 1
tensor input 16 32 20261227
node fp4 fp4_forward input - nonlinear 0
node spatial cross_mix2d nonlinear - mixed 3
node transpose transpose2d mixed - output 0
output output
\`\`\`

Node fields are:

\`\`\`text
node <node-id> <operation> <input-A> <input-B-or-dash> <output> <immediate>
\`\`\`

The immediate is reduced to four bits by operators that use it. Binary operators require two inputs. Unary operators require a dash in the second-input field. Nodes may appear in any order; dependencies are resolved by the scheduler.

## Operators

| Operator | Meaning |
|---|---|
| \`fp4_forward\` | Applies the reversible four-nibble triangular transform to consecutive row-major groups of four. |
| \`fp4_inverse\` | Applies its exact inverse. |
| \`cross_mix2d\` | Each cell combines its current value with wrapped right and down neighbours using a modular nonlinear expression. |
| \`transpose2d\` | Changes an R×C tensor into a C×R tensor without changing element order beyond the transpose. |
| \`xor_const\` | XORs each nibble with the immediate. |
| \`add_const\` | Adds the immediate modulo 16. |
| \`mul_const\` | Multiplies by the immediate modulo 16. |
| \`xor\` | Elementwise XOR of equal-shaped tensors. |
| \`add\` | Elementwise addition modulo 16 of equal-shaped tensors. |

All tensors are currently two-dimensional views over unsigned 4-bit values. The FP4 transform walks flattened row-major storage in groups of four; the 2D stencil uses row/column neighbour relationships. Tensor element counts are bounded by the parser.

## Scheduling and correctness

The runtime repeatedly selects any node whose input tensors are available. The result is a topological execution schedule; nodes in a cycle or with unresolved inputs are rejected. Elementwise binary operations require identical shapes. The demo file deliberately lists consumer nodes before producer nodes to test that the scheduler follows dependencies.

The self-test:
- Enumerates all 65,536 four-nibble inputs.
- Confirms the FP4 transform is a permutation and its inverse reconstructs every input.
- Executes the graph from the checked-in demo file.
- Compares all 512 output elements and dimensions with a separate, explicit scalar reference path.
- Prints the execution schedule and deterministic checksum.

## Current limitations

- The FP4 transform, 2D cross-mix stencil and transpose are currently scalar; AVX2 is used for four nibble-wise elementwise operations.
- The graph runtime is local to one process; it does not yet partition graph nodes across workers.
- No graph cost model, cache-aware placement or direct peer transport is implemented in this layer.
- Only a two-dimensional tensor shape is represented; higher-dimensional shape metadata is a next extension.
- \`cross_mix2d\` is a defined nonlinear stencil, not a reversible transform. Only the four-nibble triangular FP4 operator has exhaustive bijection evidence.
- A checksum is an integrity signal, not proof by itself; the graph test also compares the full output tensor against the independent reference.

## Next implementation sequence

1. Attach scalar and AVX2 kernel registrations to graph operators.
2. Add a cost model using tile size, bytes moved, cache topology and worker communication cost.
3. Partition independent graph nodes or tensor tiles across worker processes, with explicit message IDs, checksums and exact result reconciliation.
4. Add 3D/4D shape metadata and cross-lattice operators without assuming symmetry.
5. Compare full execution (packing, staging, transfer, reduction) against a tuned single-host baseline.


## AVX2 hybrid execution path

When compiled with \`-mavx2\`, the graph runtime uses 256-bit AVX2 byte-lane operations for:
- \`xor_const\`
- \`add_const\`
- elementwise \`xor\`
- elementwise \`add\`

Each result is masked to the low four bits, preserving the nibble arithmetic contract. The scalar tail handles any elements not filling a 32-byte vector. More complex \`fp4_forward\`, \`fp4_inverse\`, \`cross_mix2d\`, and \`transpose2d\` remain scalar.

The workflow builds a portable scalar binary and, when \`/proc/cpuinfo\` advertises AVX2, a separate AVX2-targeted binary. Both run the exhaustive FP4 test and the graph reference comparison. The workflow requires their final checksums to match exactly.

This is a correctness-validated hybrid kernel path, not yet evidence of a measured speedup. It stores one nibble per byte in this prototype; packed two-nibbles-per-byte execution is a separate optimization still to be implemented. The AVX2 executable is build-target-specific; a production single-binary runtime should add safe CPU-feature dispatch before selecting the AVX2 path.


## Relationship to the typed arithmetic graph

This descriptor is named \`MFLATTICE 1\` to distinguish it from the separate typed arithmetic graph format, \`MFGRAPH 1\`, implemented in \`experiments/mf_drp_graph/mf_graph.cpp\`. The formats are not interchangeable. The lattice runtime is focused on 2D nibble layouts and neighbourhood transforms; the typed arithmetic runtime is focused on packed FP4 to INT4 arithmetic and reductions. A shared graph IR is a future integration task.


## Distributed row-shard protocol

The runtime now exposes:

\`\`\`text
mf_drp_graph shard GRAPH SHARD_INDEX SHARD_COUNT OUTPUT
mf_drp_graph distributed-verify GRAPH SHARD_DIRECTORY SHARD_COUNT
\`\`\`

The first partitioned prefix is \`input -> fp4_forward -> cross_mix2d\`. Each worker computes a contiguous row range for the nonlinear tensor and the mixed tensor, plus the transformed row immediately below its owned range. The latter is the halo needed to preserve the wrapped down-neighbour dependency across partition boundaries.

A shard packet includes:
- Magic/version and shard index/count.
- Global tensor shape, owned row range and halo row index.
- Source graph-input checksum.
- Checksums for nonlinear values, mixed values and halo.
- Bounded payload sections containing FP4 values.

The coordinator checks packet dimensions before allocation, validates all checksums and metadata, verifies every row appears exactly once, and checks each halo against the corresponding row reconstructed from the other shard packets. It then executes the unsplit graph suffix and compares the output against a complete serial graph execution.

This implementation passed hosted validation in [run #52057760515](https://github.com/pirateal/MatrixFlow/actions/runs/52057760515). The coordinator verified the four row packets, checksums, exact row coverage and halo equality, then matched the complete serial graph output exactly. The GitHub workflow uses candidate-runner artifact store-and-forward and redundant shard alternatives; it is not direct worker-to-worker halo exchange. For the 16×32 demo, the logical values in the packets total 1,152 bytes (1,024 bytes of nonlinear/mixed tensors plus 128 bytes of halo values), before headers and packaging.

## Status boundary

The scalar and AVX2-hybrid single-process graph runtimes passed hosted checks in [run #52057234267](https://github.com/pirateal/MatrixFlow/actions/runs/52057234267). The four-host matrix-tile concurrency test passed in [run #52057635865](https://github.com/pirateal/MatrixFlow/actions/runs/52057635865), with 22.327 seconds of selected-shard overlap. The row-sharded graph packet/halo coordinator test passed in [run #52057760515](https://github.com/pirateal/MatrixFlow/actions/runs/52057760515), but its selected graph-shard intervals did not overlap. The graph proof is distributed correctness, not simultaneous execution.


## Timed distributed graph execution

The \`shard\` command accepts an optional duration:

\`\`\`text
mf_drp_graph shard GRAPH SHARD_INDEX SHARD_COUNT OUTPUT [DURATION_MS]
\`\`\`

For a nonzero duration, the worker repeats the FP4 transform and cross-mix prefix until the deadline. Each pass rotates row traversal order and updates a volatile checksum from the generated tensors. This forces the repeated operator work to remain observable in optimized builds while preserving identical final tensor values and packet checksums.

The hosted workflow starts all four graph-shard processes concurrently on each candidate for 30 seconds. It records nanosecond-resolution execution windows. The coordinator requires more than one compute pass for every selected shard, then checks whether the selected four-host intervals overlap before reporting a simultaneous graph pass. Hosted validation for this refinement is pending.
