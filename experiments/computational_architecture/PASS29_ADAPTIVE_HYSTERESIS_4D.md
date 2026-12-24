# Pass 29 — Adaptive Sparse/Dense Hysteresis

## Motivation

Pass28 showed that a deviation-count threshold alone can switch too late or too early. In particular, a 50% threshold switched at the final sparse iteration for 64 changed inputs, paying transition overhead for only one dense iteration and losing to always-sparse execution.

Pass29 adds a minimum remaining-work condition. It switches only when both conditions hold:

- deviation count reaches 50% of the tile grid;
- at least two iterations remain after the current sparse iteration.

This is a deliberately small policy refinement, not a claim that 50% is universally optimal.

## Correctness

The engine materializes the current state exactly at the transition, then uses dense recurrence for the remaining iterations. Tests compare its output with both Pass27 sparse execution and full perturbed recomputation for multiple input densities and minimum-remaining settings.

The corrected Pass29 CI workflow completed successfully (run 196). All 30 repository tests passed, and all six benchmark cases reported `exact_match=true`.

## Benchmark

The CI benchmark uses the same 12×12×12×12 tile grid (20,736 tiles), 1,327,104 nodes, eight iterations, seven repeats, and precomputed background as Pass28. Timings are same-process medians comparing Pass29 with always-sparse Pass27.

| Changed input tiles | Peak deviation tiles | Switched to dense? | Switch iteration | Pass27 sparse (ms) | Pass29 adaptive (ms) | Pass27 / Pass29 |
|---:|---:|:---:|---:|---:|---:|---:|
| 1 | 365 | no | — | 7.035 | 6.983 | 1.007× |
| 8 | 2,613 | no | — | 49.808 | 49.768 | 1.001× |
| 32 | 7,547 | no | — | 152.076 | 150.427 | 1.011× |
| 64 | 12,150 | no | — | 240.703 | 239.811 | 1.004× |
| 128 | 12,166 | yes | 5 | 386.833 | 361.848 | 1.069× |
| 256 | 11,774 | yes | 4 | 433.884 | 391.688 | 1.108× |

## Interpretation

The hysteresis guard prevented the late switch at 64 changed inputs that regressed in Pass28. At 1, 8, 32, and 64 inputs it stayed sparse and tracked Pass27 closely (within about 1.1%). At 128 and 256 inputs it switched early enough to leave multiple dense iterations and improved elapsed time by about 6.9% and 10.8%, respectively.

This is a useful policy improvement on this workload, but not yet a universal adaptive controller. The 50% threshold and two-iteration guard are workload- and implementation-dependent; broader grid sizes, iteration counts, topologies, and changed-input distributions still need testing.

**Benchmark boundary:** the common background trajectory is precomputed outside both timings. These are sparse-versus-adaptive perturbed-update timings, not cold-start end-to-end costs. The background evolution cost is not eliminated.

## CI

- Workflow run 196: https://github.com/actions/runs/51568021376
- Result: success; 30 tests passed; all Pass29 benchmark outputs exact.

## Reproduction

```bash
c++ -O3 -march=native -std=c++17 fp4_adaptive_hysteresis_4d.cpp -o fp4_adaptive_hysteresis_4d
for changed in 1 8 32 64 128 256; do
  ./fp4_adaptive_hysteresis_4d --tiles 12 --iterations 8 --changed-tiles "$changed" --threshold-percent 50 --min-remaining 2 --repeats 7
done
```
