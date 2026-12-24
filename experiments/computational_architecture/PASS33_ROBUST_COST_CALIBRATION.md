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

## Validation

The test suite checks clustered, even and random source patterns at 1, 3, 8 and 16 changed tiles on a small lattice, and compares every output against both Pass27 sparse execution and full perturbed recomputation.

The full CI benchmark uses the 12×12×12×12 tile grid, eight iterations, 128 and 256 changed tiles, clustered/even/random patterns, and 1%/5% margins.

## Results

Pending full GitHub Actions validation. Do not claim improved decision stability or select a new default margin until the results are available.

## Limitations

- Median sampling reduces sensitivity to outliers but does not guarantee accurate future-cost prediction.
- Three sparse iterations may not represent later frontier growth.
- Calibration is specific to the runner, compiler, cache state and current topology.
- Shared background generation and repeated calibration are outside the sparse/adaptive timing; reported timings are not cold-start end-to-end speedups.
- This remains a synchronous CPU software model, not asynchronous clockless hardware.
