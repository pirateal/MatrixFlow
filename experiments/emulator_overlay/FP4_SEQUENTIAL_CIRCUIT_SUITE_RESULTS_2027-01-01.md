# MatrixFlow FP4 Sequential Circuit Suite — 2027-01-01

Branch: `matrixflow-clocked-multidimensional-fabric-v1`

## Purpose

Extend the initial programmable FP4 clocked-netlist prototype with independently testable sequential circuits and an exhaustive small ALU. All operations are evaluated as logical synchronous state transitions by the host CPU; this is not physical FPGA hardware or a generated physical clock.

## Implemented checks

- All 16 two-input Boolean truth-table descriptors.
- Four-bit shift-register movement over logical edges.
- Four-bit Fibonacci LFSR using XOR feedback; verifies the complete 15-state nonzero cycle and return to seed.
- Exhaustive 4-bit ALU checks for all 256 operand pairs: addition and subtraction via two-input LUT-based ripple carry, plus XOR, AND and OR.
- Register clock-enable hold and synchronous reset.
- DFF-bank semantics calculate every next-state bit before committing state, preventing update-order leakage.

## Local qualification

The source was compiled with:

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -pedantic experiments/emulator_overlay/matrixflow_fp4_sequential_suite.c -o fp4_sequential_suite
./fp4_sequential_suite
```

Local result: all five test groups passed.

## CI

The workflow runs strict C11 builds and tests on GitHub-hosted Ubuntu x86-64 and ARM64. Results are published as small JSON artifacts.

## Limits and next work

This is a test suite around small LUT-derived circuits, not yet a general netlist compiler. The current shift-register and LFSR examples use explicit state-transition wiring; the ALU is exhaustively checked through LUT primitives. Next steps are a declarative netlist format, topological combinational evaluation, 1D/2D/3D/6D placement and routing of the same graph, and packed 64-lane differential tests against optimized scalar/SIMD references.
