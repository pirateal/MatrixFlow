# Pass 40 — Factorial Isolation of 4D Kernel Overheads

## Objective

Pass39 combined two low-level changes in one kernel:
- reuse the same two output/state vectors between timesteps;
- calculate periodic neighbour tile indices from direct strides rather than repeated coordinate-based \`tile_index\` calls.

Pass40 isolates these changes in a 2×2 experiment. It compares the unmodified baseline, buffer reuse only, direct stride indexing only, and both changes together. Every variant executes the same weighted heterogeneous 4D torus, GF(16) directional coupling, and nonlinear S-box.

## Four matched implementations

| Variant | Output buffers | Neighbour indexing |
|---|---|---|
| Baseline | Allocate next-state vector each timestep | Eight coordinate-based \`tile_index\` calculations |
| Reuse only | Two reusable buffers | Coordinate-based \`tile_index\` calculations |
| Stride only | Allocate next-state vector each timestep | Flattened index plus axis stride and wrap adjustments |
| Combined | Two reusable buffers | Flattened index plus axis stride and wrap adjustments |

No variant adds a neighbour schedule or per-tile topology table. Additional topology metadata is zero bytes.

## Exactness and measurement policy

- Side-2 smoke compares all four outputs against the independent scalar byte oracle.
- Side-3 case checks a second periodic geometry, with all optimized variants compared byte-for-byte to the baseline.
- Every benchmark measurement also checks the produced state against the baseline before accepting its timing.
- Each size uses four iterations and five interleaved timed repeats. The report uses median milliseconds.
- Both GCC/Linux and native MSVC/Windows compile and execute the same source.

Both jobs passed in [Pass40 GitHub Actions run #1](https://github.com/pirateal/MatrixFlow/actions/runs/51595494273).

## Linux / GCC results

The Linux runner's six-size geometric-mean ratios, relative to the baseline, are:
- Buffer reuse only: **1.0357×**.
- Direct stride indexing only: **1.0627×**.
- Combined: **1.0651×**.

| Tiles per axis | Baseline ms | Reuse only | Stride only | Combined |
|---:|---:|---:|---:|---:|
| 8 | 1.045179 | 1.0307× | 1.0637× | 1.0616× |
| 12 | 5.713297 | 1.0358× | 1.0624× | 1.0637× |
| 16 | 18.356502 | 1.0392× | 1.0627× | 1.0655× |
| 20 | 44.374482 | 1.0317× | 1.0583× | 1.0620× |
| 22 | 65.380760 | 1.0394× | 1.0651× | 1.0691× |
| 24 | 92.851146 | 1.0376× | 1.0637× | 1.0690× |

The main GCC gain is direct stride indexing. Reusing buffers adds a smaller improvement. Combined, the two changes yield approximately 6.2–6.9% across all six working sets.

## Windows / MSVC results

The native Windows runner's six-size geometric-mean ratios are:
- Buffer reuse only: **1.0007×**.
- Direct stride indexing only: **0.9951×**.
- Combined: **1.0265×**.

| Tiles per axis | Baseline ms | Reuse only | Stride only | Combined |
|---:|---:|---:|---:|---:|
| 8 | 4.560300 | 0.9827× | 1.0078× | 1.0051× |
| 12 | 23.284600 | 0.9715× | 0.9523× | 1.0118× |
| 16 | 77.199200 | 0.9943× | 1.0002× | 1.0286× |
| 20 | 189.629200 | 1.0014× | 0.9966× | 1.0255× |
| 22 | 284.509800 | 1.0409× | 1.0088× | 1.0481× |
| 24 | 399.562300 | 1.0147× | 1.0063× | 1.0405× |

MSVC does not benefit reliably from either isolated change in this test. The combined implementation is nevertheless faster across every tested size, with gains increasing on the larger working sets.

## Engineering conclusion

Pass40 supports keeping the combined implementation as the candidate optimized path, but not assuming that the two component changes have equal value across compilers:
- GCC benefits most from direct stride indexing.
- MSVC benefits most when the two changes are combined.
- The combined variant is the best geometric-mean choice on both tested toolchains.
- The result remains a CPU microbenchmark; neither GitHub-hosted runner is the user's local i5-10400.
- The kernel performs the same arithmetic and stores the same 4-bit node symbols. No compression, approximation, or numerical behavior change is involved.

The factorial result was subsequently integrated as the separate callable \`run_bits_optimized\` in \`fp4_weighted_4d_mesh.cpp\`. The original \`run_bits\` remains unchanged. Pass40's final validation run (#4) was updated to call the production candidate directly and assert \`production_kernel_exact=true\` in the smoke and six-size comparison. The main computational-architecture workflow and the Pass40 GCC/MSVC workflow both passed for that integrated source in [run #4](https://github.com/pirateal/MatrixFlow/actions/runs/51595915603).

The baseline remains available as a differential oracle. Existing Pass14/Pass38 callers have not been silently redirected; integration into additional call sites should be deliberate and retain exactness checks.

## Reproduction

Run \`run_fp4_weighted_4d_factorial_kernels_windows.bat\` from this directory. It builds with MSVC when available, otherwise MinGW GCC, validates side 2 and side 3, and runs the six-size sweep.

For a single case:

\`\`\`bat
fp4_weighted_4d_factorial_kernels.exe --tiles 16 --iterations 4 --repeats 5
\`\`\`
