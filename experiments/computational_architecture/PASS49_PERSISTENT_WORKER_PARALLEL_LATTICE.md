# Pass 49 — Persistent-Worker Parallel Weighted 4D Lattice

## Objective

The Pass47 residue-table ANF kernel is now the preferred serial path. Pass49 tests splitting its four-dimensional tile grid across CPU workers while preserving the same GF(16) operations, nonlinear ANF S-box, coefficient table and exact output.

The partition is along the outer tile coordinate \(a\). Each worker owns a disjoint contiguous range of \(a\)-slices and writes only those output tiles. All workers read the same immutable current state and input. The next-state buffer is swapped only after every worker completes the timestep.

A persistent worker group is created once per lattice invocation. Workers sleep on a condition variable between recurrence steps; no thread creation occurs inside the timestep loop.

## Exactness

- Side-2 tests compare decoded parallel output against the independent scalar byte oracle.
- Side-2, side-3 and side-4 tests exercise requested worker counts 1, 2, 4, 6, 8 and 12, clamping effective workers to the number of outer slices.
- Each benchmark output is compared byte-for-byte against the production serial ANF path before accepting timing.
- Every reported case returned \`exact_match=true\`.
- Linux/GCC and Windows/MSVC jobs both passed in [Pass49 workflow run #1](https://github.com/pirateal/MatrixFlow/actions/runs/51605481869).

## Test hosts

Both GitHub-hosted jobs exposed four logical processors:
- Linux/GCC: Intel Xeon Platinum 8370C, 48 MiB L3.
- Windows/MSVC: AMD EPYC 7763, 32 MiB L3.

The benchmark deliberately tested worker counts up to 12, including oversubscription on these four-processor runners. This is useful for identifying poor oversubscription behaviour, but it is not a substitute for measuring the local i5-10400 with its six physical cores and twelve logical processors.

## Linux/GCC scaling

Four lattice iterations, five timed repeats per implementation, median milliseconds. Speedup is serial time divided by parallel time.

| Tiles/axis | Nodes | 1 worker | 2 workers | 4 workers | 6 workers | 8 workers | 12 workers |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 262,144 | 0.99× | 1.15× | 0.72× | 0.80× | 0.71× | 0.74× |
| 12 | 1,327,104 | 1.00× | 0.86× | 0.90× | 1.03× | 1.09× | 0.99× |
| 16 | 4,194,304 | 1.00× | 1.38× | 1.15× | 1.09× | 1.07× | 1.16× |
| 20 | 10,240,000 | 1.00× | 1.44× | 1.23× | 1.14× | 1.21× | 1.24× |
| 22 | 14,992,384 | 1.00× | 1.44× | 1.14× | 1.28× | 1.22× | 1.26× |
| 24 | 21,233,664 | 0.99× | 1.38× | 1.22× | 1.22× | 1.31× | 1.23×

For sides 20–24, the geometric-mean gain is approximately **1.42× with two workers**. Four workers average about **1.20×** over those same larger cases. Small cases show coordination overhead; side 8 does not benefit from a larger worker group.

## Windows/MSVC scaling

| Tiles/axis | Nodes | 1 worker | 2 workers | 4 workers | 6 workers | 8 workers | 12 workers |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 262,144 | 0.98× | 0.85× | 0.77× | 0.61× | 0.55× | 0.52× |
| 12 | 1,327,104 | 1.00× | 1.33× | 1.42× | 1.33× | 1.19× | 1.13× |
| 16 | 4,194,304 | 1.01× | 1.06× | 1.72× | 1.44× | 2.14× | 1.49× |
| 20 | 10,240,000 | 0.99× | 1.32× | 1.78× | 1.59× | 1.68× | 1.62× |
| 22 | 14,992,384 | 1.00× | 1.59× | 1.82× | 1.73× | 1.64× | 1.73× |
| 24 | 21,233,664 | 1.02× | 1.40× | 1.88× | 1.47× | 1.86× | 1.82×

For sides 20–24, the geometric-mean gain is approximately **1.83× with four workers**. Eight workers produced the highest single measured result at side 16 (2.14×), but four workers were the stronger and more consistent setting across the largest working sets.

## Interpretation

1. Parallel execution helps when there is enough tile work to amortize coordination.
2. The best worker count depends on compiler, CPU scheduling, working-set size and available logical processors.
3. Oversubscription is not a reliable strategy. On the four-logical-processor Linux runner, two workers generally beat four or more for larger cases. On the Windows runner, four workers were strongest across the largest cases.
4. The source keeps the serial path unchanged as the reference and exposes parallel execution as a separate candidate. It does not automatically choose a worker count or silently replace existing call sites.
5. Results are hosted-runner measurements, not measurements on the local i5-10400. Use the included Windows launcher to compare 1, 2, 4, 6, 8 and 12 workers on the target machine.

## Reproduction

Run \`run_fp4_weighted_4d_parallel_windows.bat\` from this directory. It builds with MSVC when available, otherwise MinGW GCC; runs scalar-oracle and multi-side exactness tests; then benchmarks six lattice sizes and six worker counts.

For one case:

\`\`\`bat
fp4_weighted_4d_parallel.exe --tiles 24 --iterations 4 --repeats 5 --threads 6
\`\`\`
