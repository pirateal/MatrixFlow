# Pass 9 — Fused Nonlinear FP4 Feedback Lattice

## Recurrent rule

Each 64-node ring has a four-bit state per node and a fixed four-bit input. At iteration t:

`m[i] = s[i] XOR s[i-1] XOR s[i-7] XOR input[i]` (indices wrap modulo 64)

`s_next[i] = SBOX(m[i])`

All nodes update from the previous state, so the update is synchronous at the model level. The bit-sliced kernel computes the entire 64-node ring using four 64-bit planes, word rotations, XOR and the GF(16) nonlinear transform. It then repeats for a fixed iteration count.

## Why this matters

This is the first test that combines:
- multidirectional neighbour feedback,
- nonlinear 4-bit state transitions,
- multiple iterations,
- bit-sliced parallelism,
- keeping intermediate states in the bit-plane representation.

It is a small recurrent cellular/lattice computation, not yet a neural network or an arbitrary matrix multiply. The scalar oracle implements the same recurrence and is used for exact final-state comparison.

## Benchmark

The CI benchmark uses 16,384 independent rings (1,048,576 nodes) and eight feedback iterations. Inputs are encoded before timing. Each implementation includes output allocation and all recurrent updates. The scalar reference uses a precomputed 16-entry S-box lookup table, avoiding the deliberately slow inverse-search baseline from the first experiment.

State payload is 32 bytes per 64-node ring in bit-sliced form versus 64 bytes for byte-per-node state. Report speedup only alongside exact equality and the actual runner details. Encoding/decoding and any external interface overhead are excluded.

## First full CPU result

The GitHub Actions CPU run completed successfully with exact final-state equality for 1,048,576 nodes over eight iterations.

- Scalar reference: 8.712185 ms
- Bit-sliced recurrence: 0.680692 ms
- Measured ratio: 12.799×
- Bit-sliced state payload: 524,288 bytes
- Byte-per-node state payload: 1,048,576 bytes

The smoke test also passed at 4,288 nodes over five iterations (12.49× in that small run). Full workflow: https://github.com/pirateal/MatrixFlow/actions/runs/51549221691

The scalar feedback baseline uses a precomputed S-box table and explicitly computes the same wraparound neighbour rule. This is a more relevant baseline than the inverse-search scalar implementation used in the first S-box microbenchmark. Still, the bit-sliced implementation and scalar reference have different loop and data-layout characteristics; an optimised byte/SIMD kernel is the next necessary comparison.

## Limits

The model has a fixed local rule and fixed iteration count. It does not establish global asynchronous or clockless execution. It is a CPU reference for testing whether a MatrixFlow lattice can keep logic state packed while feedback propagates through its structure.
