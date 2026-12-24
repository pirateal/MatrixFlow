# Pass 30 — Measured Cost-Aware Sparse/Dense Controller

## Objective

Replace Pass29's fixed deviation threshold and remaining-iteration guard with a runtime cost comparison. The controller estimates whether the remaining sparse frontier is more expensive than materializing the current state and completing the remaining recurrence densely.

## Policy

After each sparse iteration, the controller measures the elapsed time for the complete sparse iteration, including overlay-index construction, candidate-frontier generation and deduplication, tile evaluation, and next-deviation construction.

It projects sparse future cost using the measured time per candidate tile. The next frontier is counted by actually deduplicating the next deviation tiles and their eight dependent neighbours. It does not multiply each deviation by nine: lattice neighbourhoods overlap, and that upper bound substantially overestimates the frontier at moderate/high density. Dense future cost is estimated from the measured per-iteration cost of the already-generated common background trajectory, plus a measured empty-overlay materialization calibration. It switches only when the sparse estimate exceeds dense estimate by the configured safety margin (default 5%).

This is an online empirical controller, not a theoretically optimal predictor. The frontier projection is deliberately simple and should be stress-tested against different topologies and source distributions.

## Pass 30 validation — authoritative fresh run

GitHub Actions run [51576536918](https://github.com/actions/runs/51576536918) completed successfully: all 66 workflow steps passed, including 31 tests and exact-output checks. This fresh run supersedes the earlier preliminary table below the first run.

Same-process medians on the 4D weighted lattice (12×12×12×12 tiles, 20,736 tiles, 1,327,104 nodes, 8 iterations, 7 repeats):

| Changed input tiles | Controller decision | Pass27 sparse (ms) | Pass30 (ms) | Pass27 / Pass30 |
|---:|---|---:|---:|---:|
| 1 | Stay sparse | 10.226603 | 10.198010 | 1.003× |
| 8 | Stay sparse | 72.866654 | 72.166314 | 1.010× |
| 32 | Stay sparse | 209.292541 | 209.363945 | 1.000× |
| 64 | Stay sparse | 339.108311 | 338.872007 | 1.001× |
| 128 | Stay sparse | 554.124751 | 549.135576 | 1.009× |
| 256 | Switch to dense at iteration 7 | 611.858886 | 606.595266 | 1.009× |

Every case reports exact_match=true. The cost-aware policy is effectively at parity with Pass27 for this workload, with measured differences of about -0.03% to +0.97% in runtime (small enough to be ordinary benchmark variation). It switches only for 256 changed tiles, and the benefit there is also small. This is evidence of a working exact adaptive policy, not a substantial performance breakthrough.

The same run's predictions at the final decision point for each case were:
- 1 changed: sparse future 3.668977 ms; dense future 111.749762 ms.
- 8 changed: sparse future 23.457233 ms; dense future 112.394458 ms.
- 32 changed: sparse future 55.577850 ms; dense future 111.804030 ms.
- 64 changed: sparse future 81.770585 ms; dense future 112.344070 ms.
- 128 changed: sparse future 116.379969 ms; dense future 111.832830 ms; the 5% margin prevented switching.
- 256 changed: sparse future 355.897949 ms; dense future 334.061165 ms; the controller switched.

## Accounting boundaries and limitations

- Dense step calibration is measured while generating the common background trajectory, which remains outside the sparse/adaptive timed comparison.
- Conversion calibration measures materializing an empty overlay over one background frame; it estimates copy cost but does not perfectly represent a large deviation overlay.
- The controller's decision uses the complete measured sparse-iteration cost divided by the current candidate count, then scales that per-candidate estimate by an exact deduplicated one-step frontier projection over the remaining iterations.
- Exact output is checked against both Pass27 sparse execution and full perturbed recomputation.
- Reported sparse/adaptive timings exclude shared background generation and one-time calibration. They are perturbed-update policy comparisons, not cold-start end-to-end timings.
- The measured benefit is workload-specific and marginal. Calibration error and frontier growth can still cause a suboptimal switch; these results do not establish universal optimality.
- The benchmark uses the GitHub-hosted CPU and current C++ implementation. It is not yet a hardware implementation or a result on the user's local CPU.

## Reproduction

```bash
c++ -O3 -march=native -std=c++17 fp4_cost_aware_sparse_dense_4d.cpp -o fp4_cost_aware_sparse_dense_4d
for changed in 1 8 32 64 128 256; do
  ./fp4_cost_aware_sparse_dense_4d --tiles 12 --iterations 8 --changed-tiles "$changed" --margin-percent 5 --repeats 7
done
```
