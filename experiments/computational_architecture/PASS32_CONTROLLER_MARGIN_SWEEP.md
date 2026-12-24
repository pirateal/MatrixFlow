# Pass 32 — Cost-Controller Margin Sensitivity

## Objective

Pass31 showed that spatial source geometry changes sparse-frontier work. Pass32 holds the workload and source patterns fixed while sweeping the controller's safety margin. The purpose is to determine whether the default 5% margin is too conservative, too aggressive, or reasonably stable across clustered, evenly distributed and random changes.

## Method

Reuse the Pass31 implementation and exact same source-generation rules. Benchmark 128 and 256 changed tiles for each of the three patterns. Sweep margins 0%, 1%, 5% and 10%. Use the same 4D weighted lattice, eight recurrence iterations, fixed initial state and deterministic inputs. Each case uses five timed repeats.

The controller's decision, switch iteration, predicted sparse and dense future costs, Pass27 sparse median, Pass31 adaptive median and exact output status are emitted as JSON.

## Accounting

As in Pass30/31, common background trajectory generation and calibration are outside the sparse/adaptive timed comparison. The experiment measures the perturbation-update policy, not cold-start end-to-end runtime.

## Results

Pending full GitHub Actions validation. Do not select a new default margin until the complete sweep is available and exactness passes for every case.

## Decision criteria

- Prefer a margin that avoids switching when sparse execution is clearly cheaper.
- Prefer switching only when the measured adaptive path improves on Pass27 beyond normal timing variation.
- Reject a margin that produces premature switches or any exactness mismatch.
- If no single margin works across all patterns, retain the conservative default and investigate a better frontier-growth predictor rather than tuning to one distribution.
