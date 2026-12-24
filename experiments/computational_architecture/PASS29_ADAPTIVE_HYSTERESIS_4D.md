# Pass 29 — Adaptive Sparse/Dense Hysteresis

## Motivation

Pass28 showed that a deviation-count threshold alone can switch too late or too early. In particular, a 50% threshold switched at the final sparse iteration for 64 changed inputs, paying transition overhead for only one dense iteration and losing to always-sparse execution.

Pass29 adds a minimum remaining-work condition. It switches only when both conditions hold:

- deviation count reaches 50% of the tile grid;
- at least two iterations remain after the current sparse iteration.

This is a deliberately small policy refinement, not a claim that 50% is universally optimal.

## Correctness

The engine materializes the current state exactly at the transition, then uses dense recurrence for the remaining iterations. Tests compare its output with both Pass27 sparse execution and full perturbed recomputation for multiple input densities and minimum-remaining settings.

## Benchmark

The CI benchmark uses the same 12×12×12×12 tile grid, 1,327,104 nodes, eight iterations, seven repeats, and precomputed background as Pass28. It compares Pass29 with always-sparse Pass27 for changed-input counts 1, 8, 32, 64, 128, and 256.

Pending CI validation. Results will be recorded after the workflow completes.

## Reproduction

```bash
c++ -O3 -march=native -std=c++17 fp4_adaptive_hysteresis_4d.cpp -o fp4_adaptive_hysteresis_4d
for changed in 1 8 32 64 128 256; do
  ./fp4_adaptive_hysteresis_4d --tiles 12 --iterations 8 --changed-tiles "$changed" --threshold-percent 50 --min-remaining 2 --repeats 7
done
```
