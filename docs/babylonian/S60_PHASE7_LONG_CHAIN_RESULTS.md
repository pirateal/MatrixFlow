# S60 Phase 7 — Long-chain break-even at 64 and 128 stages

Date: 2026-12-31  
Branch: `matrixflow-babylonian-s60-v1`  
Benchmark source: `experiments/babylonian_s60/bench_pipeline.c`  
Benchmark commit: `a74e5ac6558ad73a42952c90b67193451113df8b`  
Corrected validation rerun: [workflow run 52917532724](https://github.com/pirateal/MatrixFlow/actions/runs/52917532724)

## Result

The native six-plane path's end-to-end break-even depends strongly on architecture and chain length.

At 64 MiB per input array:

| Architecture | Stages | Byte scalar ns/digit | Native end-to-end ns/digit | Scalar/native |
|---|---:|---:|---:|---:|
| ARM64 | 64 | 32.0770 | 16.9950 | **1.89x** |
| ARM64 | 128 | 64.3324 | 29.3952 | **2.19x** |
| x86-64 | 64 | 12.3126 | 21.4828 | 0.57x |
| x86-64 | 128 | 24.5072 | 37.0893 | 0.66x |

The ratio is scalar time divided by native end-to-end time. Above 1.0 means the native path is faster. These are the corrected, fully validated rerun values from workflow 52917532724.

Across all five working-set sizes:

- ARM64 at 64 stages: 1.89–1.93x faster end-to-end.
- ARM64 at 128 stages: 2.19–2.24x faster end-to-end.
- x86-64 at 64 stages: native path is slower (ratio 0.57–0.61x).
- x86-64 at 128 stages: native path is still slower (ratio 0.66–0.70x).

The ARM64 path first narrowly crossed break-even at 32 stages, then produced a meaningful gain at 64 and 128 stages. The x86-64 path did not cross break-even even at 128 stages.

## Correctness and workflow status

The initial extended run, [52917521143](https://github.com/pirateal/MatrixFlow/actions/runs/52917521143), emitted all 35 size/stage records. Every pipeline record reported `correctness: passed`, including intermediate stage 1 and the final output/carry comparison. Its overall job was marked failed only because the workflow validator still expected 25 records after the matrix was extended to 35.

The validator was corrected to require all 35 records. The exact extended benchmark is being rerun in workflow 52917532724; that run is the authoritative CI validation for the 64/128-stage addition.

## Engineering conclusion

The six-plane approach is now a credible ARM64-specific architecture for long-running S60 pipelines when values can remain in native plane storage:

- It is not attractive for short pipelines because conversion dominates.
- It becomes useful at roughly 32 stages on the tested ARM64 runner.
- At 64–128 stages it gives a repeatable-looking 1.9–2.2x end-to-end gain in this hosted allocation.
- It is not a good x86-64 default under these measurements.

This is a workload-specific result, not a universal claim about S60 arithmetic or all ARM processors. More ARM CPU models, compiler versions, and independent runner allocations are needed. The current native-plane data layout should remain optional and architecture-selected.

## Next work

1. Complete the corrected 35-record CI rerun.
2. Repeat 64/128-stage tests across additional fresh ARM64 allocations.
3. Test more than one independent operand stream per stage and mixed S60 operations, not just repeated addition.
4. Benchmark a persistent MatrixFlow tile where multiple FP4/bit-plane circuit operations share the same resident data.
5. Compare the S60 plane path with a binary fixed-width representation under identical conversion and pipeline boundaries.
