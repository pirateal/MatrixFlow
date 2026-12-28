# MatrixFlow generic FP4 netlist compiler — first runner results

Date: 2026-12-28  
Branch: \`matrixflow-three-architecture-lab\`  
Successful runner test: [MatrixFlow FP4 Generic Netlist Compiler, run 52277518265](https://github.com/pirateal/MatrixFlow/actions/runs/52277518265)  
Tested source commit: \`8cd0379e1ba25c78589c92ebec70416db0b191bb\`  
Artifact: \`matrixflow-fp4-generic-netlist\` (ID 18041952709)

## Status

<badge color="success">PASS</badge> Compile, graph scheduling, exhaustive circuit correctness, cycle rejection, six benchmark profiles, checksum validation and artifact upload passed.

Validated graph:
- 59 LUT2 nodes.
- 10 input wires: A[3:0], B[3:0], OP[1:0].
- Four output wires.
- Four-bit ripple-carry ADD and XOR/AND/OR datapaths.
- One-hot operation decode and output selection.
- 64 simultaneous lane instances per bit-sliced tile.

Compiler tests:
1. Original graph compiled.
2. Gate-node storage order was reversed, with wire IDs remapped.
3. The compiler rebuilt the dependency order and evaluated the reversed graph correctly.
4. A gate was deliberately made dependent on its own output; the compiler rejected the cycle.
5. All 1,024 combinations of operands and operation selector matched the scalar ALU reference.

## Runner inventory

- AMD EPYC 9V74 80-Core Processor (guest-visible).
- Four logical CPUs.
- Hyper-V full virtualisation.
- Guest-reported L1 data 64 KiB (2 instances), L2 2 MiB (2 instances), L3 32 MiB (one shared instance).

Hosted VM topology and cache residency are not guaranteed by these reported guest values.

## Benchmark

Each result is one four-bit ALU result for an independent input lane. The generic implementation executes the same compiled 59-node LUT2 graph across 64 lanes at a time.

| Logical input footprint | Lanes | Bit-sliced tile footprint | Scalar reference G results/s | Generic netlist G results/s | Generic / scalar |
|---:|---:|---:|---:|---:|---:|
| 4 KiB | 1,024 | 1,792 B | 1.068 | 0.572 | 0.54× |
| 16 KiB | 4,096 | 7,168 B | 0.965 | 0.573 | 0.59× |
| 64 KiB | 16,384 | 28,672 B | 1.061 | 0.576 | 0.54× |
| 256 KiB | 65,536 | 114,688 B | 0.329 | 0.575 | 1.75× |
| 1 MiB | 262,144 | 458,752 B | 0.248 | 0.565 | 2.28× |
| 4 MiB | 1,048,576 | 1,835,008 B | 0.254 | 0.572 | 2.25× |

All six checksums matched. Values are specific to this graph, C implementation, compiler, and hosted runner. They are not physical gate rates, memory bandwidth, or proof of cache residency.

## Interpretation

This is the first validation of a reusable data-driven gate graph rather than one hand-written circuit expression. One generic evaluator interprets a graph of LUT2 nodes without knowing that it is an ALU. Reversing the node array also tests that the compiler uses dependencies rather than relying on the original construction order.

The generic graph is slower than the scalar reference at the three smallest profiles. At 256 KiB through 4 MiB, the generic evaluator measured roughly 1.75× to 2.28× the reference lane throughput. That performance crossover is promising, but the implementation still has room for compiler optimisation:
- fuse adjacent LUT nodes into Boolean expressions where safe;
- compile graph nodes into straight-line machine code or a compact micro-op schedule;
- schedule operations to reduce intermediate bitplane movement;
- tile by the actual target cache capacity and test under competing cache pressure.

The important result at this stage is functional generality: gate descriptors and wires can describe a circuit, a compiler can schedule it, and the same evaluator can execute the compiled netlist at 64-lane granularity.

## Next experiment: gate-defined processor control

Extend the same graph/state model to express the MF4-0 processor's PC incrementer, instruction decoder, register read/write muxes, status flags, branch condition, program counter selection and halt state. Then compare:
- the existing C-controlled processor model;
- a gate-graph-defined control plane;
- a fused bit-sliced compiled implementation.

Only after the 4-bit CPU passes state-transition tests should it be widened to 8 or 16 bits and gain stack/register windows, memory decoding, interrupts and peripherals.
