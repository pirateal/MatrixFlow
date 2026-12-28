# MatrixFlow generic FP4 gate-netlist compiler

## Purpose

Move from hand-written bit-sliced gate expressions to a reusable circuit representation. The graph is data: each node contains a four-bit LUT2 truth-table descriptor and two wire identifiers. A generic compiler validates dependencies, emits a topological execution order, and a generic evaluator executes each node across 64 independent lanes.

## Circuit generated

The experiment constructs a four-bit ALU from LUT2 nodes:
- four-bit ripple-carry ADD;
- XOR, AND and OR datapaths;
- two-bit operation decoder;
- one-hot operation selection and output mux network.

Ten input wires carry A[3:0], B[3:0], OP[1:0]; four output wires carry the result. No ALU-specific operator is hard-coded into the evaluator. The evaluator only knows how to execute a node's 4-bit LUT2 truth table.

## Compiler checks

The test:
1. compiles the normal graph;
2. reverses node storage order and remaps wire references, forcing the compiler to reconstruct dependency order;
3. corrupts a gate to depend on its own output and confirms that the cycle is rejected;
4. evaluates all 1,024 combinations of 4-bit A, 4-bit B and four ALU operations, checking against the scalar reference.

## CPU execution / cache layout

A tile contains ten 64-bit input planes and four 64-bit output planes: 112 bytes per 64 lane results. The same graph is reused for every tile. The benchmark compares the generic FP4 netlist execution with a scalar reference over logical input footprints from 4 KiB through 4 MiB. Checksums must match at every size.

The CI run captures the guest-visible CPU/cache inventory. It does not assert that the tile or workload is exclusively resident in a particular cache level. Cache contents are still managed by the CPU hardware.

## Scope

This is a generic Boolean gate graph for a four-bit ALU, not yet a fully gate-level general-purpose CPU. The next step is to express program counter, instruction decode, register file read/write muxes, status flags, branch control and instruction sequencing with the same graph/state model. Once the gate graph is general, other blocks (shifter, comparator, counter, memory decoder, DSP primitives and serial controllers) can use the same representation.

A four-bit truth-table node can express any two-input Boolean function. Composing such nodes is sufficient for arbitrary finite combinational Boolean logic. Sequential logic additionally needs explicit state and a chosen event/clock/handshake model. Pure Boolean logic does not by itself model analogue, RF, power or physical interface behaviour.


## First runner result

The generic netlist runner passed: [run 52277518265](https://github.com/pirateal/MatrixFlow/actions/runs/52277518265). Its measurements and validation coverage are recorded in [FP4_GENERIC_NETLIST_RESULTS_2026-12-28.md](FP4_GENERIC_NETLIST_RESULTS_2026-12-28.md).
