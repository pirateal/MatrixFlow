# MatrixFlow Integrated Circuit Replication Benchmark (ICRB)

ICRB is the first native CPU prototype for MatrixFlow's **cache-resident virtual circuit fabric**.

It encodes 64 independent 4-bit ALU instances as bit planes in one aligned matrix word and evaluates the same logical circuit across all 64 lanes using Boolean operations. The initial ALU supports four operations:

| Opcode | Operation | Result |
|---:|---|---|
| 0 | ADD | 4-bit sum modulo 16 plus carry-out |
| 1 | XOR | Bitwise XOR |
| 2 | AND | Bitwise AND |
| 3 | OR | Bitwise OR |

## Build

```bash
g++ -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -pthread \
  matrix_circuit_replication.cpp -o matrix_circuit_replication
```

## Run

```bash
# Exhaustive and seeded correctness tests; then 1, 4, 16 and 32 MiB working sets.
./matrix_circuit_replication --quick --output icrb-quick.json

# Larger sweep designed for a 480 MiB-class L3 target.
./matrix_circuit_replication --full --output icrb-full.json
```

The full sweep targets 16, 64, 128, 256, 384, 448, 480 and 512 MiB. It compares the bit-sliced implementation with a scalar lane-by-lane implementation and verifies all outputs against the independent scalar ALU definition.

## What this prototype proves

- The bit-plane representation correctly evaluates 64 independent 4-bit ALU instances per word.
- All 1,024 possible input/opcode combinations pass exhaustive checking.
- A seeded 65,536-lane test passes exact comparison.
- A two-stage ALU-to-ALU cascade passes exhaustive and seeded exact comparison against an independent scalar cascade reference.
- The same logical circuit template can be evaluated over a large instance population using compact matrix-style wire planes.

## What it does not prove

- It does not physically manufacture or replicate transistor-level integrated circuits.
- It does not reserve or pin data in L3; CPU caches are hardware-managed and can evict lines.
- A requested working-set size is not evidence that the complete set remained in L3. Use hardware counters and cache-latency curves on the target host.
- A local single-host benchmark is not evidence of distributed speedup.
- This is a first Boolean/bit-sliced circuit mapping, not yet the full multidimensional FP4 MatrixFlow lattice compiler.

See [docs/MATRIXFLOW_CACHE_CIRCUIT_FABRIC.md](../../docs/MATRIXFLOW_CACHE_CIRCUIT_FABRIC.md) for the architecture, measurement rules and next milestones. The connected stateful ALU → register-bank → ALU pipeline is implemented in [matrix_pipeline_benchmark.cpp](matrix_pipeline_benchmark.cpp) and included in the same CI workflow. It supports `--self-test`, `--quick` and `--full` profiles, with JSON timing reports.

The next stage, a recurrent two-ALU feedback circuit, is implemented in [matrix_feedback_benchmark.cpp](matrix_feedback_benchmark.cpp). Each 64-lane word contains a four-register bank. Every tick performs `R[src0] -> ALU0 -> R[dst0]`, then reads the updated bank for `R[src1] -> ALU1 -> R[dst1]`; stage 1 wins a same-register write conflict. The test compares all register state and outputs against a scalar reference over 32 consecutive ticks. Run it with:

```bash
g++ -std=c++20 -O3 -march=native -Wall -Wextra -Wpedantic -pthread \\
  matrix_feedback_benchmark.cpp -o matrix_feedback_benchmark
./matrix_feedback_benchmark --self-test
./matrix_feedback_benchmark --quick --output feedback-quick.json
```

The recurrent feedback CI profile is active. Run [52125046584](https://github.com/pirateal/MatrixFlow/actions/runs/52125046584) passed compilation, selector/opcode coverage and 65,536 circuits over 32 exact recurrent ticks. Its 1/4/16/32 MiB quick profile measured 1.35–1.61 billion circuit-ticks/s, 50.8×–57.0× versus the scalar reference, with exact checksums.


## Packed FP4 to shared circuit-ALU bridge

The new `matrixflow_fp4_circuit_bridge.cpp` connects a conventional packed FP4 buffer (two unsigned 4-bit values per byte) to the same reusable 64-lane bit-plane ALU used by the original ICRB executable. Shared logic is in `matrixflow_bitplane_alu.hpp`; the original ALU benchmark now calls this shared header too, so the FP4 path is not testing a duplicate arithmetic implementation.

The bridge currently implements:
- FP4 nibble packing/unpacking, including odd element counts.
- 64-value plane encoding and exact reconstruction.
- Z16 addition modulo 16 (discard final carry).
- GF(2) nibble XOR.
- An independent packed-input/packed-output scalar reference.

Run the focused tests:

```bash
g++ -std=c++20 -O3 -Wall -Wextra -Wpedantic -Werror matrixflow_fp4_circuit_bridge.cpp -o matrixflow_fp4_circuit_bridge
./matrixflow_fp4_circuit_bridge --self-test
./matrixflow_fp4_circuit_bridge --quick --output fp4-circuit-bridge.json
```

The self-test exhaustively validates all 256 input pairs for both operators, then processes 65,539 seeded FP4 nodes through packed input, shared bit-plane ALU execution and packed reconstruction. This also exercises the final partial word and odd high-nibble boundary. The quick baseline uses 65,536 nodes, validates output against a scalar implementation with the same packed interface, and writes checksums to JSON.

**Initial local result (GCC, CPU):** correctness passed. The end-to-end bit-plane path was about 31–33 million nodes/s against about 225–233 million nodes/s for the scalar packed reference. This is not an acceleration result. It shows that converting packed data into planes and immediately reconstructing it costs more than the two simple scalar operators. The next optimization should retain data in the bit-plane form across multiple MatrixFlow operations and reconstruct only at an interface boundary; then compare equivalent multi-operation workloads. No L3 residency or hardware-gate throughput is implied.

The circuit workflow now compiles and tests this bridge on each push. Manual workflow dispatch defaults to the quick profile; a full cache sweep requires explicitly selecting `full`.


## Persistent 8×8 FP4 operation chain

The FP4 bridge now includes a persistent bit-plane chain over each flattened 8×8 tile. It loads four packed FP4 inputs and executes Z16 addition, GF(2) XOR, and another Z16 addition while keeping both intermediate values in four-plane form. It reconstructs only the final result.

Self-test coverage includes all 65,536 combinations of four unsigned FP4 inputs, plus a 65,539-value random chain with odd final nibble. Quick CI retains the original single-op conversion benchmark and adds an alternating-order, median-timed comparison of the persistent three-op chain against a scalar packed reference. The quick report schema is `matrixflow.fp4-circuit-bridge.v2`. See [FP4 bridge design](../../docs/MATRIXFLOW_FP4_CIRCUIT_BRIDGE.md).


### Optimized persistent FP4 chain — validated result

GitHub Actions [run #32](https://github.com/pirateal/MatrixFlow/actions/runs/52137022055) passed compilation, exhaustive 16^4 input combinations, randomized 65,539-node odd-length reconstruction and all other quick-profile circuit tests. The packed FP4 transpose now uses a byte lookup table and direct plane-to-packed output.

Measured persistent chain: **210.15M nodes/s** for the optimized bit-plane path versus **415.32M nodes/s** for the scalar packed reference (0.506×). This improved the bit-plane path approximately 2.19× over its preceding 95.96M nodes/s implementation, but it is still slower overall. Treat this as a conversion optimization and correctness milestone, not an acceleration claim. A new test separately measures pre-encoded, plane-resident inputs to isolate the cost of repeatedly crossing the packed/plane boundary.


### Plane-resident FP4 chain — first measured advantage

GitHub Actions [run #33](https://github.com/pirateal/MatrixFlow/actions/runs/52140100659) passed all correctness tests. Its median-timed 65,536-node comparison measured:
- End-to-end packed → plane → chain → packed: 234.19M nodes/s.
- Scalar packed reference: 411.50M nodes/s.
- Plane-resident input → chain → packed output: 694.58M nodes/s (1.688× scalar).

For the resident case, the four input tensors were encoded before timing and kept in plane form. The timed operation still reconstructs the final packed output. This is evidence for the intended MatrixFlow-native residency model when the input planes already exist; it is not an end-to-end speedup once setup cost is included. A follow-up CI run measures that setup cost and its reuse break-even.


### Plane encoding amortization — run #34

GitHub Actions [run #34](https://github.com/pirateal/MatrixFlow/actions/runs/52140785462) passed. Its JSON artifact measured:
- Four-input plane encoding setup: 0.226 ms.
- Plane-resident three-op chain: 0.108 ms per execution (606.58M nodes/s).
- Scalar packed reference: 0.158 ms per execution (415.27M nodes/s).
- Calculated setup break-even: 5 reuses.

At five reuses, estimated cumulative time is 0.766 ms for setup + resident execution versus 0.790 ms for scalar, only about 3% ahead. The break-even is therefore a narrow threshold result, not a robust speedup guarantee. Run #33 was faster in the resident case (694.58M nodes/s), so variation between hosted CI runs is visible. Repeat on pinned, known CPU hardware with controlled frequency, compiler and cache counters before drawing stronger conclusions. Run #34's packed end-to-end chain was 217.57M nodes/s, still slower than scalar.
