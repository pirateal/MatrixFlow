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


## Persistent 8×8 FP4 operation chain — next integration step

The bridge now has a second data path that amortizes representation conversion across multiple operations. Each 64-lane word is interpreted as an 8×8 row-major tile (`lane = row * 8 + column`). Four input matrices are packed as FP4, loaded once into four bit-plane words, then processed without reconstructing intermediate values:

[
T_0=(A+B)\bmod16,\qquad
T_1=T_0\oplus C,\qquad
Y=(T_1+D)\bmod16.
]

Only the final (Y) tile is decoded and packed. The scalar reference consumes the same four packed inputs, executes the same three operations lane by lane, and writes the same packed output.

The self-test now exhausts all (16^4=65,536) possible four-input nibble combinations and checks a second 65,539-node randomized case to exercise multiple tiles and the final odd nibble. It also checks the row-major 8×8 tile mapping.

The quick JSON schema is now `matrixflow.fp4-circuit-bridge.v2`. It retains the old two-operation conversion baseline and adds a persistent three-operation comparison with alternating execution order and median timings. Both paths include initial packed-input decode and final packed-output reconstruction; only the MatrixFlow path keeps its intermediate state in planes. No performance conclusion should be made until the new CI report is collected.


## CI validation and first optimization result (2026-12-27)

GitHub Actions run [#32](https://github.com/pirateal/MatrixFlow/actions/runs/52137022055) compiled the bridge with warnings treated as errors and passed the exhaustive and randomized checks, including all 65,536 four-input combinations and the 65,539-node odd-length chain.

The packed-input transpose was then optimized with a 256-entry byte lookup table for packed-byte-to-plane conversion, plus direct bit-plane-to-packed output reconstruction. The measured quick-profile result was:

| Path | Nodes/s |
|---|---:|
| Optimized persistent bit-plane chain, including conversion | 210.15 million |
| Scalar packed reference | 415.32 million |
| Plane/scalar throughput ratio | 0.506× |

The immediately preceding implementation measured 95.96 million nodes/s for the bit-plane chain and 407.76 million nodes/s for scalar, so the conversion optimization improved the plane path by about 2.19× on this hosted runner. It remains approximately 1.98× slower than the scalar packed reference. The single-operation bridge also remains slower than scalar.

**Interpretation:** retaining intermediate values in planes is functionally correct, but the measured end-to-end data path still pays enough input/output representation cost to lose against the scalar implementation for this three-operation workload. This is not a speedup result. These are CPU software rates on a GitHub-hosted runner, not physical gate throughput and not evidence of L3 residency.

The next benchmark separates the end-to-end path from a plane-resident path in which four input tensors are transposed once before timing and remain in their 8×8 plane tiles during the operation chain. Both paths retain exact output checks. The separate resident-path measurement is intended to quantify the benefit of keeping MatrixFlow-native data in its working representation across stages; its result must be reported separately from the packed end-to-end result.


## Plane-resident performance result (2026-12-27)

GitHub Actions [run #33](https://github.com/pirateal/MatrixFlow/actions/runs/52140100659) passed compilation and all correctness checks. The JSON artifact records the same final output checksum for the exact plane-resident and scalar-reference comparison.

| Path | Median time | Throughput |
|---|---:|---:|
| End-to-end packed → planes → 3 operations → packed | 0.280 ms | 234.19 M nodes/s |
| Scalar packed reference | 0.159 ms | 411.50 M nodes/s |
| Plane-resident input → 3 operations → packed output | 0.094 ms | 694.58 M nodes/s |

The plane-resident path is 1.688× the scalar reference throughput (about 68.8% higher) for this three-operation workload. Its four input tensors were encoded to plane tiles before the timed section. The timed plane-resident path still includes the final packed-output allocation and reconstruction. The scalar reference reads packed inputs on each timed call. This is therefore a specific test of the MatrixFlow-native residency model, not a fully representation-neutral benchmark.

The result supports the architectural hypothesis that MatrixFlow should keep tensors in plane/lattice form across adjacent operations and only cross to a conventional packed interface at a boundary. It does not establish a general speedup for arbitrary workloads: the conversion/setup cost must be amortized, and the input reuse pattern matters. Run #34 adds a measured one-time four-input plane-encoding duration and computes the number of resident-chain reuses needed to amortize it against the scalar path. That run is pending and its result must be added separately.

All results are CPU software execution on a GitHub-hosted runner. They do not represent physical gate throughput or prove cache residency.


## Conversion amortization measurement (2026-12-27)

GitHub Actions [run #34](https://github.com/pirateal/MatrixFlow/actions/runs/52140785462) passed the complete quick workflow, including compile, exhaustive FP4 chain checks, randomized odd-length reconstruction and all circuit benchmarks.

The JSON artifact measured the four-input plane encoding setup at **0.226 ms**. For the 65,536-node three-operation chain, the median per-execution costs were **0.108 ms** for plane-resident execution and **0.158 ms** for scalar packed execution. Using the benchmark's measured setup and per-run medians:

[
N_{break-even}=
leftlceilrac{0.226}{0.158-0.108}ightceil=5
]

Thus, five reuses are the calculated break-even under this exact benchmark's input-reuse and timing model. At five runs, the cumulative estimated times are about 0.766 ms for plane encoding plus five resident executions versus 0.790 ms for five scalar executions — only about a 3% advantage at the threshold. The margin grows with additional reuses, but setup time and all three per-run medians are very small and subject to hosted-runner timing noise.

The run #34 resident path measured 606.58M nodes/s versus 415.27M nodes/s scalar (1.461×), while the packed end-to-end path measured 217.57M nodes/s. The prior run #33 resident measurement was 694.58M nodes/s (1.688×), indicating run-to-run variation. Treat this as promising evidence for the resident-representation approach, not a stable performance guarantee. Repeated measurements on controlled hardware are required.

The console output was updated in commit `d314c76` to report the encoding setup in microseconds, avoiding a misleading rounded `0.000` second display. The JSON remains the authoritative source for precise seconds. This is a CPU software benchmark; it does not prove physical gate throughput or cache residency.
