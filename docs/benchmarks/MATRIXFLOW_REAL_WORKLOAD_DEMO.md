# MatrixFlow Real Workload Demonstration: Rule 30

## Purpose

This experiment applies MatrixFlow's 64-lane bit-plane execution model to a stateful computation: a one-dimensional elementary cellular automaton (Rule 30). Each generation applies the same local Boolean rule to every cell:

```
next[i] = left[i] XOR (center[i] OR right[i])
```

The reference stores one byte per cell and updates cells individually. The bit-plane implementation stores 64 adjacent cells in one `uint64_t`; shifts align neighbouring cell bits, then one Boolean expression updates all 64 lanes.

## Why this candidate

- Exact Boolean arithmetic; no floating-point approximation.
- Repeated stateful feedback, not just a one-shot lookup.
- Natural bit-plane representation: 64 cell states per machine word.
- Produces a visual pattern; the workflow artifact contains a PPM image.
- Scalar and bit-plane outputs are compared exactly after all generations.

## Fairness boundary

The scalar reference is intentionally straightforward and is not claimed to be the best conventional implementation. This first run establishes an end-to-end bit-plane result and checks x86-64 and ARM64 portability. A fair follow-up tournament must add optimized packed-bit and compiler-vectorized baselines. Bit packing is established computer science; this experiment tests MatrixFlow's execution style, not novelty of bit parallelism.

Any speedup is relative to the byte-per-cell scalar reference on the same runner. It is not a claim of 100x over optimized SIMD, nor proof of physical hardware replication or cache residency.

## Reproduction

```sh
g++ -O3 -DNDEBUG -std=c++17 experiments/real_workloads/rule30_bench.cpp -o rule30_bench
./rule30_bench 32768 4096 7
```

The executable reports median times over seven repetitions, cell updates per second, speedup, a final-state digest, and correctness. The workflow also produces `rule30-demo.ppm` and `rule30-result.json`.

## Next tests

1. Add optimized scalar and compiler-vectorized byte-array references.
2. Add a second workload (CRC batches or Boolean state-machine banks).
3. Test a two-dimensional Life automaton with exact bit-sliced neighbour counting.
4. Profile instructions, cache misses and bandwidth before making cache-residency claims.
5. Add Mandelbrot separately as a floating-point/vector workload. Do not force 4-bit ALU semantics onto complex iteration; compare against optimized AVX2/NEON with identical precision and output checks.
