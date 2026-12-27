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
