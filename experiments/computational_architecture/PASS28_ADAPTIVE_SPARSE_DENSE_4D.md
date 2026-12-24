# Pass 28 — Adaptive Sparse-to-Dense 4D FP4 Lattice

## Hypothesis

Sparse deviation propagation is attractive when only a small fraction of tiles differ from a common background. As the deviation set grows, generation-stamped lookup and candidate-frontier bookkeeping can cost more than advancing a dense state.

Pass28 tests a hybrid policy: begin with Pass27 sparse propagation, then switch to ordinary dense recurrence when the next sparse deviation set reaches a configurable fraction of all tiles.

## Transition rule

For a lattice with N tiles and threshold τ:

`switch to dense when |D_(t+1)| >= τN`

At the transition, the current perturbed state is materialized exactly as the background frame plus its sparse deviations. The remaining iterations use the full weighted 4D recurrence with the changed input. The output is bit-exact with full recomputation.

## Correctness

The Python test checks nine combinations (three changed-input counts × three thresholds) against both the Pass27 sparse output and the full perturbed reference. The CI benchmark also checks exact equality before reporting timing. The complete repository workflow passed, including all 62 job steps.

Successful run: https://github.com/actions/runs/51565326006

## Measurements

Same-process medians, milliseconds; 12×12×12×12 tile grid (20,736 tiles; 1,327,104 FP4 nodes), eight iterations, seven repeats. Shared background trajectory is precomputed outside both timings.

| Changed input tiles | Threshold | Switched? | Switch iteration | Peak deviations | Pass27 sparse | Pass28 adaptive | Sparse / adaptive |
|---:|---:|:---:|---:|---:|---:|---:|---:|
| 1 | 25% | no | — | 365 | 8.181 | 8.056 | 1.015× |
| 1 | 50% | no | — | 365 | 8.431 | 8.281 | 1.018× |
| 1 | 75% | no | — | 365 | 8.414 | 8.286 | 1.015× |
| 8 | 25% | no | — | 2,613 | 58.762 | 58.533 | 1.004× |
| 8 | 50% | no | — | 2,613 | 59.117 | 58.996 | 1.002× |
| 8 | 75% | no | — | 2,613 | 56.910 | 56.570 | 1.006× |
| 32 | 25% | yes | 7 | 6,083 | 165.488 | 203.615 | 0.813× |
| 32 | 50% | no | — | 7,547 | 167.216 | 165.401 | 1.011× |
| 32 | 75% | no | — | 7,547 | 169.761 | 169.377 | 1.002× |
| 64 | 25% | yes | 5 | 6,290 | 271.868 | 343.923 | 0.790× |
| 64 | 50% | yes | 7 | 10,507 | 274.040 | 292.616 | 0.937× |
| 64 | 75% | no | — | 12,150 | 273.139 | 273.208 | 1.000× |
| 128 | 25% | yes | 4 | 8,226 | 446.057 | 421.323 | 1.059× |
| 128 | 50% | yes | 5 | 12,166 | 444.280 | 420.048 | 1.058× |
| 128 | 75% | yes | 6 | 16,053 | 453.437 | 430.197 | 1.054× |
| 256 | 25% | yes | 3 | 6,665 | 495.125 | 461.454 | 1.073× |
| 256 | 50% | yes | 4 | 11,774 | 468.979 | 435.295 | 1.077× |
| 256 | 75% | yes | 5 | 16,078 | 489.847 | 465.463 | 1.052× |

## Interpretation

The adaptive policy is not automatically faster. Switching too early is harmful: with 32 changed input tiles at a 25% threshold, adaptive execution was about 19% slower; with 64 changed tiles it was about 27% slower. At 64 changed tiles, waiting until 75% avoided the bad switch but yielded effectively no improvement.

At 128 and 256 changed input tiles, switching to dense recurrence improved measured time by approximately 5–8%. The best tested point was 256 changed tiles with a 50% threshold: 468.979 ms to 435.295 ms (1.077×). At low densities the policy correctly stayed sparse and added little overhead.

This is a useful proof that sparse-to-dense transition can help at higher perturbation densities, but a fixed threshold is not yet a robust policy. The next step should estimate marginal sparse cost versus dense cost (or use a short rolling timing/cost model) rather than relying only on deviation count. A better policy should avoid the early-switch regressions observed here.

## Measurement boundary and limitations

The common background trajectory is precomputed outside both Pass27 and Pass28 timings. This isolates sparse/dense policy cost; it is not a cold-start end-to-end comparison. A production implementation must include the cost of generating any required background and compare against a dense path with equivalent setup costs.

The dense transition is a software algorithmic switch, not asynchronous hardware. The lattice still performs real state updates and consumes time and energy. FP4 here denotes four-bit GF(16) symbols in the weighted nonlinear lattice, not IEEE FP4 floating point.

## Reproduction

```bash
c++ -O3 -march=native -std=c++17 fp4_adaptive_sparse_dense_4d.cpp -o fp4_adaptive_sparse_dense_4d
for changed in 1 8 32 64 128 256; do
  for threshold in 25 50 75; do
    ./fp4_adaptive_sparse_dense_4d --tiles 12 --iterations 8 --changed-tiles "$changed" --threshold-percent "$threshold" --repeats 7
  done
done
```
