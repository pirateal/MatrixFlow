# Pass 24 — Queue-Based Delta Propagation on a Weighted 4D FP4 Lattice

## Objective

Pass23 proved that a local input perturbation can be propagated exactly against a precomputed common/background trajectory. Its dirty-frontier discovery scans the entire tile grid every iteration. Pass24 replaces that discovery step with a compact queue of changed tiles and their dependent neighbours.

The lattice remains a synchronous recurrence. This is a software delta-propagation model, not asynchronous hardware and not a claim that the background trajectory is free.

## Model

- Four-dimensional periodic tile grid.
- Each tile contains 64 four-bit symbols.
- Eight orthogonal neighbour directions.
- Heterogeneous GF(16) directional coefficients.
- XOR aggregation followed by the nonlinear GF(16) inverse/affine S-box.
- One common/background trajectory is computed once from the unperturbed input.
- A perturbed trajectory is reconstructed by recalculating only tiles whose state can differ from the background.

For a changed tile, its own next state and the next states of its eight dependent neighbours may differ. The queue therefore enqueues the changed tile and its eight reverse dependants. Persistent input changes are re-enqueued at every logical step.

## Pass24 queue implementation

The first queue version removed full-grid dirty-frontier discovery but still had two avoidable O(number-of-tiles) operations per iteration:
1. scanning the input-change bitmap to re-enqueue persistent source tiles;
2. clearing a full-size marker array.

The follow-up implementation removes both:
- builds a compact list of changed source tile IDs once;
- uses generation-stamped markers to avoid clearing the marker array each iteration;
- visits only the current dirty queue and its local dependants when constructing the next queue.

A rare generation counter wrap performs a full marker reset; this cannot occur in normal short runs.

## Correctness

The test compiles the C++17 implementation and compares queue propagation against both:
- Pass23's scan-based delta propagation;
- complete recomputation of the perturbed lattice.

The comparison is byte-for-byte exact. CI also runs density cases with 1, 8, 64 and 256 changed input tiles on a 12×12×12×12 tile grid (20,736 tiles; 1,327,104 FP4 nodes; eight iterations).

## Initial density sweep (before eliminating the residual scans)

GitHub Actions run 161, before the marker/source-list optimisation:

| Changed input tiles | Queue delta (ms) | Scan delta (ms) | Full perturbed recompute (ms) | Exact |
|---:|---:|---:|---:|---|
| 1 | 10.915 | 16.878 | 852.995 | yes |
| 8 | 70.120 | 74.937 | 852.384 | yes |
| 64 | 315.769 | 317.741 | 851.602 | yes |
| 256 | 575.310 | 567.523 | 853.016 | yes |

The queue reduced time for sparse changes, but at 256 changed tiles the scan method was slightly faster. This was the reason to eliminate the remaining full-grid source scan and marker clear.

These timings are for a shared-background experiment: the common trajectory is precomputed outside the timed perturbed update. They do not represent total cost from a cold start. The full perturbed baseline is timed independently and recomputes the perturbed trajectory from the initial state.

## Follow-up optimisation

The latest source change replaces per-iteration bitmap scans and marker clears with:
- a compact persistent list of changed input tile IDs;
- generation-stamped visited markers;
- local queue propagation.

The new CI run must be consulted before quoting updated performance numbers.

## Interpretation and limitations

This experiment explores an important MatrixFlow direction: computation as local state transitions plus dependency propagation, where unchanged regions can reuse a known common trajectory.

It does not eliminate the physical work of evolving the common background. A real accelerator would need to maintain that background, track deviations efficiently, and account for memory traffic, queue contention, and synchronization. Future work should test:
- sparse-to-dense crossover over a wider perturbation range;
- multiple simultaneous and spatially clustered perturbations;
- persistent delta encoding instead of copying a full state snapshot;
- queue capacity and memory-bandwidth costs;
- multithreaded producer/consumer scheduling;
- asynchronous execution semantics with a separate proof of equivalence.

## Reproduction

```bash
c++ -O3 -march=native -std=c++17 fp4_queue_delta_4d.cpp -o fp4_queue_delta_4d
for changed in 1 8 64 256; do
  ./fp4_queue_delta_4d --tiles 12 --iterations 8 --changed-tiles "$changed" --repeats 5
done
```
