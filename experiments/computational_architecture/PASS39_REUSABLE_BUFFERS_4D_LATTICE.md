# Pass 39 — Reusable Buffers and Stride-Based Neighbours

## Objective

Pass38 showed that the weighted 4D bit-sliced recurrence was substantially faster than the byte-per-node route on the hosted benchmark CPU. Pass39 targets avoidable overhead inside the bit-sliced kernel itself: per-timestep allocation of the output vector and repeated periodic-neighbour index construction.

## Kernel change

The new \`run_bits_reuse\` path retains the same 64-node tile representation, four GF(16) bit planes, eight directional couplings, coordinate-dependent coefficients, and nonlinear S-box.

It makes two implementation changes:

1. Allocate the current and next-state vectors once per invocation. Swap them after each timestep. The original Pass14 routine allocates a new next-state vector on every timestep.
2. Compute neighbour indices from the flattened tile index and four fixed axis strides. Periodic wrap is a conditional stride adjustment; no repeated multidimensional \`tile_index\` calls or modulo operations are needed for the eight neighbours.

No neighbour lookup table or per-tile topology metadata is added. The new path adds **zero topology bytes** per tile.

For a four-iteration call, the two routines therefore allocate:
- Pass14 baseline: one current-state copy plus four next-state vectors (five vector allocations).
- Pass39: one current-state copy plus one reusable next-state vector (two vector allocations).

## Exactness

- Side-2 smoke: Pass39 output is checked against the independent Pass14 scalar byte oracle.
- Side-3 test: Pass39 output is compared byte-for-byte with the existing Pass14 bit-sliced implementation, exercising periodic wrap on a different grid geometry.
- Every benchmark size checks the optimized output against the baseline output before accepting the timing sample.
- All checks passed in [GitHub Actions run #2](https://github.com/pirateal/MatrixFlow/actions/runs/51594771075).

## Six-size benchmark

The dedicated GitHub Actions run used four recurrence iterations and five timed repeats per path. Reported values are median milliseconds. Both implementations use the same generated inputs and return exactly identical bit-plane state.

| Tiles per axis | Logical nodes | Pass14 baseline ms | Pass39 reusable-buffer ms | Baseline / Pass39 |
|---:|---:|---:|---:|---:|
| 8 | 262,144 | 0.796364 | 0.781281 | 1.0193× |
| 12 | 1,327,104 | 4.374033 | 4.333282 | 1.0094× |
| 16 | 4,194,304 | 14.177186 | 13.783741 | 1.0285× |
| 20 | 10,240,000 | 34.148486 | 33.492481 | 1.0196× |
| 22 | 14,992,384 | 49.894184 | 48.925814 | 1.0198× |
| 24 | 21,233,664 | 71.559863 | 70.315373 | 1.0177× |

Across the six working sets, the geometric-mean speed ratio is **1.0190×**, or approximately **1.9% faster**. The median case improved by approximately 1.94%. The gain is consistent but small; it should be treated as an implementation cleanup, not a new architectural breakthrough.

Machine-readable results are archived as the \`matrixflow-pass39-buffer-reuse-sweep\` artifact from [run #2](https://github.com/pirateal/MatrixFlow/actions/runs/51594771075).

## Interpretation and limits

- The benchmark is a single-thread CPU microbenchmark on a GitHub-hosted Linux runner. It is not a measurement on the user's i5-10400.
- The optimization preserves the same arithmetic and data representation. It does not reduce the information content or claim lossless compression.
- The 1.9% result is specific to this weighted 4D recurrence, compiler, and runner. Other workloads and compilers may differ.
- The current kernel still performs eight directional plane shifts and eight GF(16) constant multiplications per tile per timestep. Those arithmetic operations are a better next target than adding larger neighbour tables, which would increase cache traffic.

## Reproduction

On Windows, run \`run_fp4_weighted_4d_reuse_buffers_windows.bat\` from this directory. It builds with MSVC when available, otherwise MinGW GCC; then runs the scalar-oracle smoke test and the same six working-set sizes.

For one manually selected case:

\`\`\`bat
fp4_weighted_4d_reuse_buffers.exe --tiles 16 --iterations 4 --repeats 5
\`\`\`


## Native Windows/MSVC cross-check

A second workflow run validated the same source with MSVC on \`windows-latest\`, using \`/O2\`. The source was fetched directly at the workflow commit, avoiding the repository's Windows checkout-path issue. Compile, scalar-oracle smoke, all six working-set cases, and artifact upload passed in [workflow run #3](https://github.com/pirateal/MatrixFlow/actions/runs/51595091287).

| Tiles per axis | Pass14 baseline ms | Pass39 reusable-buffer ms | Baseline / Pass39 |
|---:|---:|---:|---:|
| 8 | 0.887400 | 0.909200 | 0.9760× |
| 12 | 4.472200 | 4.557300 | 0.9813× |
| 16 | 15.308500 | 14.464200 | 1.0584× |
| 20 | 37.365300 | 35.554800 | 1.0509× |
| 22 | 61.666800 | 60.999600 | 1.0109× |
| 24 | 95.140400 | 86.488100 | 1.1000× |

The geometric-mean ratio across these six cases is **1.0287×**. The first two small cases regress by about 2%; the larger cases improve, with the largest case about 10% faster. This differs from the Linux/GCC run, where all six cases improved by roughly 0.9–2.9%.

This confirms the important engineering point: allocation reuse and direct stride indexing are safe and can help, but their value depends on working-set size, compiler, and CPU. Do not treat the Pass39 variant as an unconditional replacement on all machines. The native Windows artifact is \`matrixflow-pass39-windows-msvc-sweep\`; it belongs to run #3 above. Neither hosted runner is the user's local i5-10400.
