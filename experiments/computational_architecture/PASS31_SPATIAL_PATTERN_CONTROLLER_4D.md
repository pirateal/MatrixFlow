# Pass 31 — Spatial Distribution Stress Test for the Cost-Aware Controller

## Objective

Test whether Pass30's measured sparse/dense controller behaves consistently when the same number of changed input tiles are arranged in different spatial patterns. Source count alone is not enough: in a multidimensional lattice, clustered changes can have strongly overlapping neighbour frontiers, while dispersed changes may create a much larger candidate frontier.

## Patterns

- **clustered:** choose tiles in increasing 4D toroidal Manhattan distance from the lattice centre.
- **even:** deterministic farthest-point sampling on the 4D torus.
- **random:** deterministic shuffle using a fixed seed derived from lattice size and source count.

The same initial state, base input, changed-tile perturbation rule, 4D topology, recurrence, and cost-controller margin are used for each pattern. Only source locations differ.

## Correctness and CI

GitHub Actions run [51579734233](https://github.com/actions/runs/51579734233) completed successfully: all 69 workflow steps passed, including 33 tests. All 12 pattern/density correctness cases matched both Pass27 sparse execution and full perturbed recomputation exactly.

## Benchmark results

Authoritative fresh run: same-process, 3 repeats, 12×12×12×12 tiles (20,736 tiles; 1,327,104 FP4 nodes), eight iterations, 5% switching margin. Background generation and calibration are outside the timed sparse/adaptive comparison.

| Pattern | Changed | Peak deviations | Candidate tile-iterations | Decision | Pass27 ms | Pass31 ms | Ratio |
|---|---:|---:|---:|---|---:|---:|---:|
| Clustered | 8 | 884 | 1,410 | Sparse | 19.403 | 19.361 | 1.002× |
| Clustered | 32 | 1,689 | 2,649 | Sparse | 36.401 | 36.546 | 0.996× |
| Clustered | 128 | 3,061 | 4,874 | Sparse | 66.524 | 67.307 | 0.988× |
| Clustered | 256 | 4,616 | 7,405 | Sparse | 103.017 | 103.526 | 0.995× |
| Even | 8 | 2,919 | 5,034 | Sparse | 69.785 | 69.683 | 1.001× |
| Even | 32 | 10,295 | 16,921 | Sparse | 240.366 | 239.190 | 1.005× |
| Even | 128 | 12,208 | 12,400 | Dense at 5 | 468.342 | 418.882 | 1.118× |
| Even | 256 | 8,336 | 4,269 | Dense at 3 | 550.877 | 463.809 | 1.188× |
| Random | 8 | 2,903 | 4,979 | Sparse | 68.771 | 68.996 | 0.997× |
| Random | 32 | 9,211 | 15,166 | Sparse | 213.846 | 214.919 | 0.995× |
| Random | 128 | 10,026 | 10,879 | Dense at 5 | 433.849 | 398.092 | 1.090× |
| Random | 256 | 11,732 | 8,755 | Dense at 4 | 514.101 | 450.443 | 1.141× |

Every case reports exact_match=true. In this run, clustered inputs remain sparse even at 256 changes; evenly distributed and random inputs switch at 128 and 256 changes. The measured gains for the latter cases are approximately 9–19%. This differs from the earlier Pass31 run, where some decisions were different: the cost model uses runtime timing calibration, so machine load and timing variation can change the switch decision. Run-to-run decision stability is itself a required engineering target.

## Engineering interpretation

1. **Spatial locality matters.** For 256 changes, candidate work is 7,405 tile-iterations when clustered, 4,269 for the even pattern after early dense switching, and 8,755 for random. Peak deviation counts and candidate frontiers vary with geometry and propagation history.
2. **A count-only threshold is inadequate.** Equal source counts produce materially different frontier sizes and update costs.
3. **The cost controller can select dense execution when useful**, but its decision boundary is sensitive to timing calibration. A hardware scheduler should use robust cost estimates, not a single noisy timing sample.
4. **No universal speedup is established.** This is a synchronous CPU software experiment with common background precomputed, not a clockless hardware implementation or cold-start speedup.

## Accounting limits

- Dense background trajectory generation and calibration are excluded from the sparse/adaptive timed comparison.
- Three repeats provide an exploratory performance signal; the later margin sweep uses five repeats.
- The controller's frontier prediction is a one-step measured-cost estimate, not a globally optimal schedule.
