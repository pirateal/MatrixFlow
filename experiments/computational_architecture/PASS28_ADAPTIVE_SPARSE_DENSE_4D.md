# Pass 28 — Adaptive Sparse-to-Dense 4D FP4 Lattice

## Hypothesis

Sparse deviation propagation is attractive when only a small fraction of tiles differ from a common background. As the deviation set grows, generation-stamped lookup and candidate-frontier bookkeeping can cost more than simply advancing a dense state.

Pass28 tests a hybrid policy: begin with Pass27 sparse propagation, then switch to ordinary dense recurrence when the next sparse deviation set reaches a configurable fraction of all tiles.

## Transition rule

For a lattice with N tiles and threshold τ:

`switch to dense when |D_(t+1)| >= τN`

At the transition, the current perturbed state is materialized exactly as the background frame plus its sparse deviations. The remaining iterations use the full weighted 4D recurrence with the changed input. The output is therefore intended to be bit-exact with full recomputation.

The benchmark sweeps thresholds 25%, 50%, and 75%, and changed-input counts 1, 8, 32, 64, 128, and 256.

## Correctness

The Python test checks nine combinations (three changed-input counts × three thresholds) against both the Pass27 sparse output and the full perturbed reference. The CI benchmark repeats exact equality checks before reporting timing.

## Measurement boundary

The shared background trajectory is precomputed outside both Pass27 and Pass28 timings. The benchmark compares the adaptive policy against always-sparse Pass27 under the same precomputed-background condition. It does not claim a cold-start speedup over full recomputation: a production implementation must include the cost of generating any required background and should compare against a dense path with equivalent setup costs.

## Results

Pending the first successful GitHub Actions run. Results will be recorded here, including threshold, switch iteration, deviation density, exactness, and same-process median timings.

## Reproduction

```bash
c++ -O3 -march=native -std=c++17 fp4_adaptive_sparse_dense_4d.cpp -o fp4_adaptive_sparse_dense_4d
for changed in 1 8 32 64 128 256; do
  for threshold in 25 50 75; do
    ./fp4_adaptive_sparse_dense_4d --tiles 12 --iterations 8 --changed-tiles "$changed" --threshold-percent "$threshold" --repeats 7
  done
done
```
