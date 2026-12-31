# S60 Phase 6 — End-to-end chained native-plane pipeline

Date: 2026-12-31  
Branch: `matrixflow-babylonian-s60-v1`  
Validated workflow: [run 52917257500](https://github.com/pirateal/MatrixFlow/actions/runs/52917257500)  
Tested commit: `71d23a303d961a79a0f2e9c46e3943d21a48eba2`

## Why this test was added

Phase 5 showed a large ARM64 improvement when the S60 data was already stored as six bit planes. That kernel-only comparison deliberately excluded byte-to-plane and plane-to-byte conversion. This phase measures whether the speedup survives when MatrixFlow receives byte-oriented data, converts it to native planes, runs multiple dependent S60 additions, and converts the final result back.

The benchmark uses a chained operation:

- Stage 1: `S1 = (A + B + carry_in) mod 60`, with a base-60 carry-out.
- Later stages: `Snext = (Scurrent + C + carry_current) mod 60`.
- The same operand C is reused, and carry-out from each stage feeds the next stage.

The native path transposes the inputs once, keeps all intermediate results in bit planes, and transposes only the final output. The timed region includes both input and output conversion. The byte scalar path performs the same number of dependent stages in byte arrays.

Stage counts tested: 2, 4, 8, 16 and 32. Working sets: 256 KiB, 1 MiB, 4 MiB, 16 MiB and 64 MiB per input array. Five samples are taken per combination and median times are reported. All intermediate first-stage outputs and final outputs/carries are checked against the scalar reference.

## Results at 64 MiB

Nanoseconds per digit; lower is better.

| Stages | ARM64 byte scalar | ARM64 native end-to-end | ARM64 ratio | x86-64 byte scalar | x86-64 native end-to-end | x86-64 ratio |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.9422 | 7.5364 | 0.13x | 0.7903 | 12.4654 | 0.06x |
| 4 | 1.8839 | 8.0300 | 0.23x | 1.5725 | 13.2213 | 0.12x |
| 8 | 3.7607 | 9.0073 | 0.42x | 3.1302 | 14.7636 | 0.21x |
| 16 | 7.5286 | 10.9274 | 0.69x | 6.1842 | 17.5828 | 0.35x |
| 32 | 15.0486 | 14.8039 | **1.02x** | 12.1896 | 23.6733 | 0.51x |

The ratio is scalar time divided by native end-to-end time; values above 1.0 mean native planes are faster.

### Interpretation

- **ARM64:** Conversion is expensive. Two through sixteen stages are slower end-to-end despite the much faster native bit-plane kernel. At 32 stages the native path narrowly wins, by about 1.7% at 64 MiB. Across all five working sets, the 32-stage advantage is small (roughly 1.02–1.04x).
- **x86-64:** Native planes remain slower end-to-end at every tested stage count, including 32 stages. The compute-only native kernel was approximately tied with byte scalar in Phase 5 on the first allocation and slower on the repeat allocation; the conversion cost compounds that disadvantage.
- **Persistent native layout matters:** the Phase 5 ARM64 kernel-only advantage (about 5–7x) does not translate into a similar application-level gain when input and output conversion are required.
- **Current decision:** do not replace byte S60 arithmetic with native planes globally. Preserve the native-plane kernel as an ARM64-specific option for workloads that can retain plane-form data across many operations. The measured break-even is near 32 chained stages on this runner, and the advantage there is too small to justify a default change.

## Validation

Run 52917257500 passed on Ubuntu x86-64 and Ubuntu ARM64. It validated all 25 size/stage combinations, all intermediate-stage checks, final sums and carries, the existing S60 test suite, all native benchmarks, the MCCE adapter, JSONL validation and artifact upload.

The separate Phase 5 native-kernel measurements were also repeated on fresh allocations:

- ARM64 native-plane arithmetic remained about 5.4–5.6x faster than byte scalar in the repeat.
- x86-64 did not reproduce a consistent native-plane win.

The extended 64- and 128-stage measurements are recorded in [Phase 7](S60_PHASE7_LONG_CHAIN_RESULTS.md). The successful corrected run shows a 1.34–1.63x ARM64 end-to-end gain at those chain lengths, while x86-64 remains slower. The extended run's first attempt passed all per-record correctness checks but had a stale 25-record validator; the corrected 35-record rerun is tracked in workflow 52917532724.

## Reproduction

Run the `.github/workflows/matrixflow-babylonian-s60.yml` workflow on branch `matrixflow-babylonian-s60-v1`. The pipeline source is `experiments/babylonian_s60/bench_pipeline.c`. Raw pipeline JSONL is uploaded with the runner/cache metadata.
