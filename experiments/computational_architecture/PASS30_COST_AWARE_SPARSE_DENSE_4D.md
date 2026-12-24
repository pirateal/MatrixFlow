# Pass 30 — Measured Cost-Aware Sparse/Dense Controller

## Objective

Replace Pass29's fixed deviation threshold and remaining-iteration guard with a runtime cost comparison. The controller estimates whether the remaining sparse frontier is more expensive than materializing the current state and completing the remaining recurrence densely.

## Policy

After each sparse iteration, the controller measures the elapsed time for the candidate-tile update. It estimates the next sparse frontier as the larger of the current candidate count and the source-plus-nine-neighbour bound implied by the newly observed deviations, capped at the full tile count.

It projects sparse future cost using the measured time per candidate tile. The next frontier is counted by actually deduplicating the next deviation tiles and their eight dependent neighbours. It does not multiply each deviation by nine: lattice neighbourhoods overlap, and that upper bound substantially overestimates the frontier at moderate/high density. Dense future cost is estimated from the measured per-iteration cost of the already-generated common background trajectory, plus a measured empty-overlay materialization calibration. It switches only when the sparse estimate exceeds dense estimate by the configured safety margin (default 5%).

This is an online empirical controller, not a theoretically optimal predictor. The frontier projection is deliberately conservative/simple and should be stress-tested against different topologies and source distributions.

## Accounting boundaries

- Dense step calibration is measured while generating the common background trajectory, which remains outside the sparse/adaptive timed comparison.
- Conversion calibration measures materializing an empty overlay over one background frame; it estimates copy cost but does not perfectly represent a large deviation overlay.
- The controller's decision uses the complete measured sparse-iteration cost divided by the current candidate count, then scales that per-candidate estimate by a one-step frontier projection over the remaining iterations.
- Exact output is checked against both Pass27 sparse execution and full perturbed recomputation.
- Reported sparse/adaptive timings exclude the shared background generation and one-time calibration. They are therefore perturbed-update policy comparisons, not cold-start end-to-end timings.
- Calibration error and frontier growth can cause a suboptimal switch; measured decisions must not be presented as universally optimal.

## First-run diagnosis and measurement correction

The first successful CI run passed all exactness tests but systematically underestimated sparse cost at higher change densities. Inspection showed the timer began only after overlay construction and candidate-frontier generation, while the reported sparse policy timing included those operations. The controller was therefore comparing a partial sparse-step measurement against a full dense-step measurement. The timer boundary has been moved to the start of each sparse iteration so both estimates include the work they are intended to represent. The corrected controller requires a fresh full CI benchmark before any performance conclusion.

## Corrected frontier projection

The first complete corrected-timer run (GitHub Actions run 204) passed all 31 tests and exact-output checks. It showed that the previous projection still used a loose nine-neighbours-per-deviation upper bound. For changed-input counts 32, 64 and 256, this triggered premature dense switching and was slower than remaining sparse. The frontier estimator now builds the exact next candidate set with generation-stamped deduplication, including the original changed-input source tiles. This changes only the controller's prediction; the sparse/dense arithmetic and exactness checks are unchanged. A fresh CI run is required before assessing whether the policy improves performance.

## Reproduction

```bash
c++ -O3 -march=native -std=c++17 fp4_cost_aware_sparse_dense_4d.cpp -o fp4_cost_aware_sparse_dense_4d
for changed in 1 8 32 64 128 256; do
  ./fp4_cost_aware_sparse_dense_4d --tiles 12 --iterations 8 --changed-tiles "$changed" --margin-percent 5 --repeats 7
done
```

CI results will be appended after the first complete run.
