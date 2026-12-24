# Pass 31 — Spatial Distribution Stress Test for the Cost-Aware Controller

## Objective

Test whether Pass30's measured sparse/dense controller behaves consistently when the same number of changed input tiles are arranged in different spatial patterns. Source count alone is not enough: in a multidimensional lattice, clustered changes can have strongly overlapping neighbour frontiers, while dispersed changes may create a much larger candidate frontier.

## Patterns

- **clustered:** choose tiles in increasing 4D toroidal Manhattan distance from the lattice centre.
- **even:** deterministic farthest-point sampling on the 4D torus. Each next source maximizes its minimum toroidal Manhattan distance from the already selected sources.
- **random:** deterministic shuffle using a fixed seed derived from lattice size and source count.

The same initial state, base input, changed-tile perturbation rule, 4D topology, recurrence, and cost-controller margin are used for each pattern. Only source locations differ. The Pass30 controller and its cost model are reused unchanged.

## Correctness

Each case compares the adaptive output with both Pass27 sparse execution and full perturbed recomputation. The test suite covers all three patterns at 1, 3, 8 and 16 changed tiles on a small 4D lattice, and rejects unknown pattern names.

## Benchmark configuration

GitHub Actions benchmarks 8, 32, 128 and 256 changed tiles for each pattern on the 12×12×12×12 tile grid (20,736 tiles; 1,327,104 FP4 nodes), eight recurrence iterations, 5% switching margin and three timed repeats. The shared background trajectory and its dense-step calibration are generated outside the timed sparse/adaptive comparison, as in Pass30.

## Interpretation limits

This is a software stress test of spatial distribution, not asynchronous hardware. Three repeats provide an exploratory signal; small timing differences should be treated as noise. A successful exactness result establishes that the controller preserves recurrence semantics for these patterns, not that its cost predictions are optimal. Sparse-update timings continue to exclude common background generation, so they are not cold-start end-to-end speedups.

Benchmark results will be appended after the full CI run completes.
