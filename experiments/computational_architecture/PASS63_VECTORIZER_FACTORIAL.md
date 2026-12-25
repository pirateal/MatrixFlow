# Pass 63 — Vectorizer Factorial Results

Date: 2026-12-25  
Branch: `mf-computational-architecture`  
Workflow: [Pass 63 vectorizer factorial](https://github.com/pirateal/MatrixFlow/actions/runs/51711104578)  
Workflow commit: `09cadff3e6e5f2ff5aea1c2a8ebe4ed23154d83c`

## Purpose

Separate the contribution of GCC loop vectorization from SLP vectorization, and compare MSVC's default optimizer with its vectorizer disabled. This is a compiler/code-generation experiment only; it does not change the production kernel.

## Validation

Both CI jobs completed successfully:

- Linux/GCC: four build variants compiled; all smoke exactness checks passed.
- Windows/MSVC: default and vectorizer-disabled builds compiled; both smoke exactness checks passed.
- For every measured size, every build produced `exact_match=true` and the same checksum for that size.

The benchmark used a heterogeneous weighted 4D torus, six tile-axis sizes (8, 12, 16, 20, 22, 24), four iterations and seven repeats. The reported `kernel_ms` is the benchmark's selected timing statistic. CI reported hardware concurrency of 4 on both runners; these are hosted-runner measurements, not measurements on the user's i5-10400.

## GCC results

Disabling loop vectorization made the kernel slower at every size:

| Tile axis | Default (ms) | Loop vectorization disabled (ms) | Penalty |
|---:|---:|---:|---:|
| 8 | 0.676909 | 0.688095 | 1.65% |
| 12 | 3.399524 | 3.519541 | 3.53% |
| 16 | 10.795352 | 11.160862 | 3.39% |
| 20 | 26.094808 | 27.105799 | 3.87% |
| 22 | 38.325187 | 39.714086 | 3.62% |
| 24 | 54.801309 | 56.562967 | 3.21% |

Geometric-mean effect: default vectorization was approximately **3.1% faster** than disabling loop vectorization across these six sizes.

Disabling SLP vectorization was effectively neutral: its per-size changes versus default were +0.09%, -1.09%, -0.23%, approximately 0.00%, -0.43%, and -0.60% (positive means slower). The geometric-mean advantage was only about 0.4%, too small to justify a special build mode without repeated confirmation.

Disabling both loop and SLP vectorization was slower at every size, with penalties from 1.65% to 3.98% (geometric-mean penalty approximately 3.3%).

## MSVC results

Disabling MSVC vectorization produced mixed results across the six sizes:

| Tile axis | Default (ms) | Vectorizer disabled (ms) | Change |
|---:|---:|---:|---:|
| 8 | 0.862800 | 0.881600 | +2.18% |
| 12 | 4.321600 | 4.428000 | +2.46% |
| 16 | 14.762000 | 14.527000 | -1.59% |
| 20 | 35.709100 | 34.497000 | -3.39% |
| 22 | 50.454100 | 50.764300 | +0.61% |
| 24 | 81.864200 | 85.633900 | +4.60% |

The arithmetic mean change was +0.81% (vectorizer-disabled build slower); the geometric-mean effect was approximately 0.8% slower. The variation is large enough that this does **not** support disabling MSVC vectorization.

## Engineering decisions

1. Keep GCC loop vectorization enabled. It has the clearest repeatable benefit in this pass and was faster at every tested size.
2. Do not force-disable SLP. Its measured contribution is near the noise floor in this experiment.
3. Keep MSVC's default optimizer settings. The vectorizer-disabled result is mixed and slightly worse overall.
4. Do not change the production kernel based on this pass. The experiment changes compiler flags, not the kernel's data layout or algorithm.
5. Treat these numbers as hosted-runner evidence only. Re-run on a pinned/local CPU (especially the target i5-10400) before making hardware-specific claims.

## Artifacts

The workflow uploaded:
- `matrixflow-pass63-linux-vectorizer`: GCC JSONL timings, vectorization report, and default assembly listing.
- `matrixflow-pass63-windows-vectorizer`: MSVC JSONL timings.

The workflow passed both Linux/GCC and Windows/MSVC jobs. Artifact IDs: `17819525468` and `17818029853`.
