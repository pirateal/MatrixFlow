# Pass 33 — Robust Cost Calibration for the Sparse/Dense Controller

## Motivation

Pass31/32 showed that the same deterministic workload can lead to different switch decisions across CI runs because the controller estimates future cost from short runtime samples. A scheduler should not flip decisions due to one noisy timing sample.

## Design

Pass33 keeps Pass30's exact deduplicated frontier projection and switching policy, but makes the cost inputs more robust:

- Dense-step calibration is repeated five times per background step; the median is used.
- Empty-overlay materialization calibration is repeated five times; the median is used.
- Sparse per-candidate cost is measured over complete sparse iterations. The controller uses the median of the most recent three per-candidate measurements rather than only the latest iteration.
- The history window and calibration repeat count are configurable for testing.
- The recurrence, sparse/dense transition, source patterns and exact output requirements are unchanged.

The calibration work occurs outside the timed sparse/adaptive comparison. This deliberately tests the stability of the decision model, not cold-start runtime.

## Validation and results

GitHub Actions run [51581565040](https://github.com/actions/runs/51581565040) completed successfully: all 71 workflow steps passed, including 35 tests. All 12 pattern/density test cases matched Pass27 sparse execution and full perturbed recomputation exactly. All six production-size benchmark cases also report exact_match=true.

Production-size benchmark: 12×12×12×12 tiles, 1,327,104 nodes, eight iterations, three timed repeats, calibration repeats=5, sparse history window=3. Table entries show switch decision and Pass27 sparse time divided by robust adaptive time.

| Pattern / changes | Margin | Decision | Pass27 sparse (ms) | Pass33 robust (ms) | Ratio |
|---|---:|---|---:|---:|---:|
| Clustered / 128 | 1% | Sparse | 67.754 | 68.050 | 0.996× |
| Clustered / 128 | 5% | Sparse | 67.904 | 67.898 | 1.000× |
| Clustered / 256 | 1% | Sparse | 103.451 | 103.535 | 0.999× |
| Clustered / 256 | 5% | Sparse | 103.373 | 103.539 | 0.998× |
| Even / 128 | 1% | Dense at iteration 4 | 471.113 | 414.863 | 1.136× |
| Even / 128 | 5% | Dense at iteration 5 | 470.959 | 420.135 | 1.121× |
| Even / 256 | 1% | Dense at iteration 3 | 554.003 | 466.151 | 1.188× |
| Even / 256 | 5% | Dense at iteration 3 | 553.243 | 464.776 | 1.190× |
| Random / 128 | 1% | Dense at iteration 5 | 433.076 | 398.005 | 1.088× |
| Random / 128 | 5% | Dense at iteration 6 | 440.897 | 404.637 | 1.090× |
| Random / 256 | 1% | Dense at iteration 4 | 518.703 | 448.636 | 1.156× |
| Random / 256 | 5% | Dense at iteration 4 | 515.183 | 449.766 | 1.145× |

## Interpretation

1. The robust controller preserves the spatial distinction: clustered changes remain sparse, while even/random high-density cases switch to dense execution.
2. The 1% margin tends to switch one iteration earlier than 5% in even/128 and random/128. The observed runtime differences are modest; 5% is slightly better in some cases and 1% in others.
3. Median calibration and a three-step sparse history produce sensible decisions in this run, but one CI run is not enough to establish cross-run stability. Repeat on independent runners and on actual target CPUs before changing the default margin.
4. The best next step is to validate the controller under controlled CPU load and compare prediction error against observed remaining sparse/dense cost.

## Accounting and limitations

- Dense background trajectory generation and repeated calibration are excluded from the sparse/adaptive timed comparison.
- Median sampling reduces sensitivity to outliers but does not guarantee accurate future-cost prediction.
- Three sparse iterations may not represent later frontier growth.
- Calibration is specific to the runner, compiler, cache state and current topology.
- Reported timings are perturbation-update policy comparisons, not cold-start end-to-end speedups.
- This remains a synchronous CPU software model, not asynchronous clockless hardware.
