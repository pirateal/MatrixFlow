# Pass 30 — Measured Cost-Aware Sparse/Dense Controller

## Objective

Replace Pass29's fixed deviation threshold and remaining-iteration guard with a runtime cost comparison. The controller estimates whether the remaining sparse frontier is more expensive than materializing the current state and completing the remaining recurrence densely.

## Policy

After each sparse iteration, the controller measures the elapsed time for the candidate-tile update. It estimates the next sparse frontier as the larger of the current candidate count and the source-plus-nine-neighbour bound implied by the newly observed deviations, capped at the full tile count.

It projects sparse future cost using the measured time per candidate tile. Dense future cost is estimated from the measured per-iteration cost of the already-generated common background trajectory, plus a measured empty-overlay materialization calibration. It switches only when the sparse estimate exceeds dense estimate by the configured safety margin (default 5%).

This is an online empirical controller, not a theoretically optimal predictor. The frontier projection is deliberately conservative/simple and should be stress-tested against different topologies and source distributions.

## Accounting boundaries

- Dense step calibration is measured while generating the common background trajectory, which remains outside the sparse/adaptive timed comparison.
- Conversion calibration measures materializing an empty overlay over one background frame; it estimates copy cost but does not perfectly represent a large deviation overlay.
- The controller's decision uses current measured sparse step cost and a one-step frontier projection, extrapolated over remaining iterations.
- Exact output is checked against both Pass27 sparse execution and full perturbed recomputation.
- Reported sparse/adaptive timings exclude the shared background generation and one-time calibration. They are therefore perturbed-update policy comparisons, not cold-start end-to-end timings.
- Calibration error and frontier growth can cause a suboptimal switch; measured decisions must not be presented as universally optimal.

## Reproduction

```bash
c++ -O3 -march=native -std=c++17 fp4_cost_aware_sparse_dense_4d.cpp -o fp4_cost_aware_sparse_dense_4d
for changed in 1 8 32 64 128 256; do
  ./fp4_cost_aware_sparse_dense_4d --tiles 12 --iterations 8 --changed-tiles "$changed" --margin-percent 5 --repeats 7
done
```

CI results will be appended after the first complete run.
