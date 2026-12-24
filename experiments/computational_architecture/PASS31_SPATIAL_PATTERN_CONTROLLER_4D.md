# Pass 31 — Spatial Distribution Stress Test for the Cost-Aware Controller

## Objective

Test whether Pass30's measured sparse/dense controller behaves consistently when the same number of changed input tiles are arranged in different spatial patterns. Source count alone is not enough: in a multidimensional lattice, clustered changes can have strongly overlapping neighbour frontiers, while dispersed changes may create a much larger candidate frontier.

## Patterns

- **clustered:** choose tiles in increasing 4D toroidal Manhattan distance from the lattice centre.
- **even:** deterministic farthest-point sampling on the 4D torus. Each next source maximizes its minimum toroidal Manhattan distance from the already selected sources.
- **random:** deterministic shuffle using a fixed seed derived from lattice size and source count.

The same initial state, base input, changed-tile perturbation rule, 4D topology, recurrence, and cost-controller margin are used for each pattern. Only source locations differ. The Pass30 controller and its cost model are reused unchanged.

## Correctness and CI

GitHub Actions run [51578097085](https://github.com/actions/runs/51578097085) completed successfully: all 68 workflow steps passed, including 33 tests. All 12 pattern/density correctness cases matched both Pass27 sparse execution and full perturbed recomputation exactly.

## Benchmark results

Configuration: 12×12×12×12 tiles (20,736 tiles; 1,327,104 FP4 nodes), eight recurrence iterations, 5% switching margin, three timed repeats. Shared background generation and dense-step calibration are outside the timed sparse/adaptive comparison.

| Pattern | Changed tiles | Peak deviations | Evaluated tile-iterations | Controller | Pass27 sparse (ms) | Pass31 (ms) | Pass27 / Pass31 |
|---|---:|---:|---:|---|---:|---:|---:|
| Clustered | 8 | 884 | 1,410 | Sparse | 22.917 | 22.885 | 1.001× |
| Clustered | 32 | 1,689 | 2,649 | Sparse | 43.560 | 43.519 | 1.001× |
| Clustered | 128 | 3,061 | 4,874 | Sparse | 80.356 | 80.867 | 0.994× |
| Clustered | 256 | 4,616 | 7,405 | Sparse | 122.426 | 123.161 | 0.994× |
| Even | 8 | 2,919 | 5,034 | Sparse | 83.004 | 82.508 | 1.006× |
| Even | 32 | 10,295 | 16,921 | Sparse | 280.812 | 280.780 | 1.000× |
| Even | 128 | 19,971 | 32,721 | Sparse | 547.173 | 548.032 | 0.998× |
| Even | 256 | 18,498 | 17,549 | Dense at iteration 5 | 638.968 | 626.806 | 1.019× |
| Random | 8 | 2,903 | 4,979 | Sparse | 82.008 | 82.191 | 0.998× |
| Random | 32 | 9,211 | 15,166 | Sparse | 252.722 | 253.201 | 0.998× |
| Random | 128 | 18,395 | 30,252 | Sparse | 505.130 | 507.001 | 0.996× |
| Random | 256 | 20,385 | 35,726 | Sparse | 595.503 | 598.926 | 0.994× |

All cases report exact_match=true. Pass31 is generally close to Pass27 timing; the only clear policy improvement in this small three-repeat sweep is the evenly distributed 256-tile case, where it switches at iteration 5 and is about 1.9% faster. Treat small timing differences as noise.

## Engineering interpretation

1. **Spatial locality matters.** At 256 sources, clustered changes require 7,405 candidate tile-iterations, versus 17,549 for even placement and 35,726 for random placement. The cluster's overlapping 4D neighbourhoods reduce the amount of distinct work.
2. **A count-only threshold is inadequate.** Equal source counts can produce very different deviation-frontier sizes and candidate work.
3. **The controller is conservative.** It switched only for the even/256 case. It did not switch for random/256, even though the predicted future sparse cost was slightly above the dense estimate, because the configured 5% safety margin was not reached.
4. **No universal speedup is established.** This validates exactness and exposes the role of spatial distribution; it does not show a substantial performance gain over Pass27.

## Accounting limits

- Dense background trajectory generation and calibration are excluded from the sparse/adaptive timed comparison.
- The benchmark has three timed repeats; small differences should be treated as normal run-to-run noise.
- The controller's frontier prediction is a one-step measured-cost estimate, not a globally optimal schedule.
- This remains a synchronous CPU software model, not clockless hardware or a physical NPU implementation.
