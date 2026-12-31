# MatrixFlow Event-Driven FP4 Netlist — 2027-01-01

Branch: `matrixflow-clocked-multidimensional-fabric-v1`

## Design decision: move away from clock cycles

This experiment deliberately removes the global logical clock scheduler from the execution path. There is no tick loop, cycle counter, clock phase, or edge barrier. Inputs arrive as tokens; a LUT cell fires once both input tokens are available; its output token enables downstream cells. This is a small deterministic dataflow engine, not an asynchronous physical circuit and not a claim of zero host scheduling overhead.

The prior clocked fabric remains as a comparison/reference experiment. It is not the intended execution model for this branch's next phase.

## Netlist

A four-bit ripple-carry adder is represented as two-input LUT cells using truth-table descriptors:
- XOR: `0x6`
- AND: `0x8`
- OR: `0xe`

The graph is evaluated by token readiness. Each LUT receives two input tokens and produces a 64-bit packed output, representing 64 independent operand lanes.

## Placement and routing profiles

The same graph is mapped to:
- 1D: 64 positions
- 2D: 8×8
- 3D: 4×4×4
- 6D: 2×2×2×2×2×2

The current router computes wrapped Manhattan hop estimates between each cell and its two input sources. These are topology-cost estimates, not network latency or physical wire-delay measurements. All four layouts execute the same logical graph; topology differences affect placement and route-hop count only.

## Verification

Four 64-lane batches exhaust all 256 pairs of four-bit operands. Each topology's five output bitplanes are compared exactly with independently computed integer addition. CI compiles with strict C11 warnings-as-errors and runs on Ubuntu x86-64 and ARM64.

## Limits

- The compiler currently builds one fixed 4-bit adder graph; it is not yet a general-purpose netlist file parser.
- The event scheduler uses a host-side queue and scans pending cells for newly ready inputs. It is a correctness prototype, not a high-performance scheduler.
- The packed 64-lane datapath uses host uint64 operations. It is a representation-level parallelism technique, not 64 physical CPUs.
- No physical clock is generated. No claim is made that host CPU clock/frequency limits are bypassed.
- Route hops are abstract topology estimates; congestion, wire timing and physical placement are not modelled.

## Next work

Introduce a declarative netlist description and a general dependency index, then benchmark token scheduling against the previous cycle-stepped reference and optimized scalar/SIMD implementations. Scale node count and state size across cache boundaries.
