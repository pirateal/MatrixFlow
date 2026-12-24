# Pass 18 — Same-process three-way CPU comparison

## Question

Does the four-plane FP4 lattice remain competitive when compared directly with the byte-per-node scalar and explicit AVX2 implementations on the same inputs, process, runner, and benchmark rounds?

## Method

- Reuses the Pass 14 weighted heterogeneous 4D recurrence and deterministic input seed.
- Executes scalar byte, explicit AVX2 byte, and bit-sliced FP4 end-to-end variants in one process.
- Bit-sliced timing includes byte-to-plane encoding, recurrence, and plane-to-byte decoding.
- All variants use the same input state, static input, topology, coefficients, iteration count, and exact output oracle.
- Each variant is warmed before measurement. Measurement order rotates each round to reduce fixed ordering bias; median is reported.
- Checks exact output equality across all three variants before timing.
- Includes allocation and output construction in each timed function. Checksum consumption prevents dead-code elimination.
- Default workload: 12×12×12×12 tiles, 1,327,104 nodes, eight iterations, nine rounds.

## Interpretation limits

This is a much fairer comparison than comparing results from separate workflow runs, but it is still a CPU microbenchmark. The scalar path is a correctness-oriented byte oracle; AVX2 is a hand-written SIMD implementation. Results depend on compiler, CPU, frequency, cache state, and hosted-runner contention. The packed path's end-to-end cost includes conversion, but no claim is made about energy, power, or cache residency.

## Results

Results are appended after the first successful GitHub Actions run.
