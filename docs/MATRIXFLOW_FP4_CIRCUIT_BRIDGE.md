# MatrixFlow Packed FP4 to Circuit Bridge

**Status:** first CPU prototype implemented; exhaustive arithmetic and end-to-end reconstruction tests pass locally; GitHub Actions validation added with a quick profile by default.

## Objective

Connect MatrixFlow's packed four-bit data representation to the 64-lane Boolean circuit fabric. The bridge must preserve every FP4 nibble exactly, expose the same arithmetic semantics as the shared circuit ALU, and reconstruct packed outputs without loss.

This is a software representation bridge. It is not a claim that FP4 is a hardware floating-point format: this prototype treats each four-bit node as an unsigned integer in the range 0–15.

## Shared circuit kernel

The reusable implementation lives in `experiments/circuit_replication/matrixflow_bitplane_alu.hpp`.

Each 64-bit word is a Boolean wire plane across 64 independent lanes. Four planes represent 64 FP4 values:

`plane[0..3]` — bit 0 through bit 3 of each lane's nibble.

Four 64-bit planes occupy 32 bytes, matching the raw payload size of 64 packed FP4 nibbles (two per byte). The original `matrix_circuit_replication.cpp` now imports this header instead of maintaining a separate copy of the ALU kernel. The packed FP4 bridge calls the same shared implementation.

The shared ALU opcode mapping is:

| Opcode | Operation | Semantics |
|---:|---|---|
| 0 | ADD | Z16 addition, (a+b) mod 16 |
| 1 | XOR | GF(2) bitwise XOR across the four nibble bits |
| 2 | AND | Nibble-wise bitwise AND |
| 3 | OR | Nibble-wise bitwise OR |

The bridge currently exposes Z16 and GF(2) operations. AND and OR remain available through the shared ALU primitive.

## Data path

1. Read two unsigned FP4 values from each packed byte (low nibble first, then high nibble).
2. Convert up to 64 values from each operand into four 64-bit wire planes.
3. Execute the shared bit-plane ALU for Z16 addition and GF(2) XOR.
4. Reconstruct the 64 lane results into four-bit values.
5. Pack two result nibbles per byte.

The final partial 64-lane word is zero-padded internally and only valid input lanes are written back. Odd total element counts are supported; the unused high nibble in the final packed byte is not interpreted as an extra value.

## Correctness gates

The local prototype passes:

- Pack/unpack round-trip over all 16 FP4 values.
- Odd element-count handling and final high-nibble boundary.
- Exhaustive 16×16 input-pair checks for Z16 and GF(2).
- 65,539 seeded random FP4 values (an odd count) through packed input → 64-lane bit planes → shared ALU → packed reconstruction.
- Exact output comparison with an independent scalar reference using the same packed input/output interface.
- Rejection of input values outside 0–15.
- GCC build with `-std=c++20 -O3 -Wall -Wextra -Wpedantic -Werror`.

## Initial quick benchmark and interpretation

The quick profile processes 65,536 FP4 nodes and writes a JSON report containing elapsed times, nodes/second, output checksums and exactness.

One local run measured approximately:

| Path | Throughput |
|---|---:|
| End-to-end bit-plane bridge | 31–33 million nodes/s |
| Scalar packed reference | 225–233 million nodes/s |

The current bridge is slower for this very small operator sequence because it converts packed nibbles into wire planes and immediately reconstructs them. This is an important result, not a failed correctness test. The architecture should avoid repeatedly crossing representation boundaries.

**Next optimization hypothesis:** convert a tile into planes once, retain intermediate values in the bit-plane representation across a chain of MatrixFlow operations (for example Z16 → GF(2) mixing → another Z16 transform), and reconstruct only at an interface boundary. Then benchmark the same multi-operation workload on both bit-plane and scalar paths. The comparison must use the same inputs, operation count, output checks and working-set size.

No speedup claim is made from the current quick baseline. It is a correctness and overhead baseline, not evidence of physical gate throughput or cache residency.

## Commands

```bash
g++ -std=c++20 -O3 -Wall -Wextra -Wpedantic -Werror \
  experiments/circuit_replication/matrixflow_fp4_circuit_bridge.cpp \
  -o matrixflow_fp4_circuit_bridge

./matrixflow_fp4_circuit_bridge --self-test
./matrixflow_fp4_circuit_bridge --quick --output fp4-circuit-bridge.json
```

## CI policy

`.github/workflows/matrixflow-circuit-replication.yml` compiles and self-tests the bridge and runs its small quick baseline on code pushes. Manual runs now default to `quick`; the longer ICRB/pipeline/feedback full profiles require explicitly choosing `full`. The separate Xeon acquisition workflow is not triggered by this bridge.
