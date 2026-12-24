# Pass 30 — Measured Cost-Aware Sparse/Dense Controller

## Objective

Replace Pass29's fixed deviation threshold and remaining-iteration guard with a runtime cost comparison. The controller estimates whether the remaining sparse frontier is more expensive than materializing the current state and completing the remaining recurrence densely.

## Policy

After each sparse iteration, the controller measures the elapsed time for the complete sparse iteration, including overlay-index construction, candidate-frontier generation and deduplication, tile evaluation, and next-deviation construction.

It projects sparse future cost using the measured time per candidate tile. The next frontier is counted by actually deduplicating the next deviation tiles and their eight dependent neighbours. It does not multiply each deviation by nine: lattice neighbourhoods overlap, and that upper bound substantially overestimates the frontier at moderate/high density. Dense future cost is estimated from the measured per-iteration cost of the already-generated common background trajectory, plus a measured empty-overlay materialization calibration. It switches only when the sparse estimate exceeds dense estimate by the configured safety margin (default 5%).

This is an online empirical controller, not a theoretically optimal predictor. The frontier projection is deliberately simple and should be stress-tested against different topologies and source distributions.

## Pass 30 validation

GitHub Actions run [51575365059](https://github.com/actions/runs/51575365059) completed successfully: all 66 workflow steps passed, including 31 tests and exact-output checks.

Same-process medians on the 4D weighted lattice (12×12×12×12 tiles, 20,736 tiles, 1,327,104 nodes, 8 iterations, 7 repeats):

| Changed input tiles | Controller decision | Pass27 sparse (ms) | Pass30 (ms) | Pass27 / Pass30 |
|---:|---|---:|---:|---:|
| 1 | Stay sparse | 7.709620 | 7.623521 | 1.011× |
| 8 | Stay sparse | 53.079128 | 53.250943 | 0.997× |
| 32 | Stay sparse | 153.176379 | 153.695007 | 0.997× |
| 64 | Stay sparse | 246.580813 | 247.332682 | 0.997× |
| 128 | Switch to dense at iteration 6 | 402.832352 | 385.408253 | 1.045× |
| 256 | Switch to dense at iteration 4 | 448.945756 | 420.368883 | 1.068× |

Every case reports exact_match=true. The controller stays sparse at lower densities and switches for 128 and 256 changed tiles, where the measured policy improved runtime by approximately 4.5% and 6.8%, respectively. At 8–64 changed tiles, results are effectively parity with Pass27; the small differences are within ordinary benchmark variation.

## Accounting boundaries and limitations

- Dense step calibration is measured while generating the common background trajectory, which remains outside the sparse/adaptive timed comparison.
- Conversion calibration measures materializing an empty overlay over one background frame; it estimates copy cost but does not perfectly represent a large deviation overlay.
- The controller's decision uses the complete measured sparse-iteration cost divided by the current candidate count, then scales that per-candidate estimate by an exact deduplicated one-step frontier projection over the remaining iterations.
- Exact output is checked against both Pass27 sparse execution and full perturbed recomputation.
- Reported sparse/adaptive timings exclude shared background generation and one-time calibration. They are perturbed-update policy comparisons, not cold-start end-to-end timings.
- The measured benefit is workload-specific and modest. Calibration error and frontier growth can still cause a suboptimal switch; these results do not establish universal optimality.
- The benchmark uses the GitHub-hosted CPU and current C++ implementation. It is not yet a hardware implementation or a result on the user's local CPU.

## Reproduction

```bash
c++ -O3 -march=native -std=c++17 fp4_cost_aware_sparse_dense_4d.cpp -o fp4_cost_aware_sparse_dense_4d
for changed in 1 8 32 64 128 256; do
  ./fp4_cost_aware_sparse_dense_4d --tiles 12 --iterations 8 --changed-tiles "$changed" --margin-percent 5 --repeats 7
done
```
