# Layer-adaptive MatrixFlow w2 representation selector

**Branch:** `mf-npu-w2-adaptive-selector-v1`  
**Target checkpoint:** `FlameF0X/TinyMoE-100m-2x8-retrained`  
**Execution:** GitHub-hosted CPU runners  
**State:** selector prototype and synthetic tests implemented; exact-head unit gate passed; 64-prompt real-checkpoint run requested by the current branch commit.

## Why a per-layer selector is needed

The prior real-checkpoint sweep used 32 prompts, a 24/8 calibration/held-out split, base expert-axis rank 2 and residual ranks 1/2/4/8/16. On layers 0, 3, 6 and 9, the rank-16 result was:

| Layer | Held-out token-output error | Storage reduction vs dense FP16 | Expert coverage |
|---:|---:|---:|---|
| 0 | 3.418% | 2.441× | Incomplete |
| 3 | 54.102% | 2.286× | Complete |
| 6 | 38.295% | 2.291× | Complete |
| 9 | 35.227% | 2.327× | Incomplete |

The current representation is not suitable as a uniform all-layer format. In particular, layers 3 and 6 have complete expert coverage but very high output error. Also, the reference factorized-plus-residual path is slower than dense grouped projection on the CPU.

The selector therefore treats representation choice as a constrained, per-layer decision. It must preserve dense FP16 when no compressed candidate meets the configured validation contract.

## Three disjoint data splits

The real-checkpoint workflow captures 64 fixed prompts in one forward pass for layers 0, 3, 6 and 9.

| Split | Prompt IDs | Purpose |
|---|---|---|
| Calibration | 0–31 | Fit expert-axis factors and per-expert activation-conditioned residuals |
| Validation | 32–47 | Choose the smallest candidate meeting the configured output-error limit |
| Final test | 48–63 | Evaluate the frozen validation choice exactly once |

The three prompt ranges must be disjoint and each split must contain selected routed assignments. The selector records per-expert coverage in every split.

**The final-test split is not used to fit factors/residuals or choose candidate ranks.** After a candidate is fixed using calibration and validation, the final-test split checks generalization. A failed final-test error or coverage gate sets the release recommendation to dense fallback; it does not tune or replace the already reported candidate with another compressed configuration.

## Candidate space and selection rule

Default candidate sweep:

- Expert-axis base ranks: 2, 4, 6 and 7 (rank 7 is the maximum centered rank for eight experts).
- Activation-conditioned residual ranks: 8, 16, 32 and 64.
- Minimum assignments per expert in both calibration and validation: 4.
- Initial maximum validation token-output relative error: 5% (0.05).

A candidate is eligible only if:

1. All experts meet the calibration and validation assignment minimum.
2. Its router-weighted validation token-output relative error is within the configured error budget.
3. Its FP16 factor-plus-residual tensor payload is smaller than the dense FP16 weight bank.

Among eligible candidates, the selector chooses the one with the smallest factor-plus-residual storage. If no candidate is eligible, it selects exact dense FP16 fallback for the layer.

This initial selector does not yet include INT4/INT8 candidates. Those may be added only with measured numerical error, fallback behavior and exact storage accounting.

## Metrics and accounting

Each layer report records:

- per-expert assignment coverage for calibration, validation and final test;
- every candidate's base/residual ranks, validation error, storage and eligibility;
- selected mode, parameters and storage ratio;
- final-test token-output error and whether it passes the configured limit;
- dense grouped and selected CPU median timings on the same final-test assignment set;
- release recommendation and explicit rejection reasons.

The current storage figures count FP16 factor and residual tensor payload only. They exclude metadata, alignment, routing tables, temporary buffers, and dispatch overhead. CPU timings are reference timings, not a fused SIMD/CUDA kernel benchmark.

## Dense fallback contract

Dense fallback must be exact against the same grouped dense reference, report zero relative output error against itself, and account for the complete dense FP16 weight payload. The selector never compresses an under-sampled expert silently: incomplete calibration/validation coverage prevents compressed selection for that layer.

A compressed candidate may be selected by validation and still fail on the final test. In that case the report preserves the validation-selected candidate for audit but recommends dense FP16 for release.

## Reproduction

The unit workflow is:

`.github/workflows/matrixflow-moe-w2-adaptive-selector-v1.yml`

It runs:
- Python compilation of the selector and capture code;
- synthetic low-rank selection;
- dense fallback under a strict error budget;
- dense fallback for incomplete validation coverage;
- a final-test independence test;
- prompt-range overlap rejection.

The optional real-checkpoint job downloads the public model, captures the four selected layers over 64 prompts, executes the candidate sweep for each layer, validates the report schema and uploads traces/reports.

## First real-checkpoint selector result — 2026-12-25

The real-checkpoint workflow passed on commit
`0d8dd1fc6f1f14f8e2a689c18565c0de72196c7e`:

[GitHub Actions run #51744703827](https://github.com/pirateal/MatrixFlow/actions/runs/51744703827)  
[Artifact: four traces and adaptive selector reports](https://github.com/pirateal/MatrixFlow/actions/runs/51744703827/artifacts/17832551402)  
**Artifact size:** approximately 26.5 MB; 30-day retention.

The run captured **931 valid tokens and 1,862 top-2 expert assignments per layer** over 64 prompts. It used prompts 0–31 for calibration, 32–47 for validation and 48–63 for final testing.

### Selector decision

All four layers selected dense FP16 fallback under the initial 5% validation output-error budget:

| Layer | Calibration / validation / final-test coverage | Best smaller candidate | Validation error | Storage reduction | Selector decision |
|---:|---|---|---:|---:|---|
| 0 | Incomplete / incomplete / incomplete | No candidate evaluated | — | — | Dense fallback |
| 3 | Complete / complete / complete | Base rank 6 + residual rank 16 | 18.089% | 1.067× | Dense fallback |
| 6 | Complete / complete / complete | Base rank 6 + residual rank 32 | 22.146% | 1.004× | Dense fallback |
| 9 | Incomplete / incomplete / incomplete | No candidate evaluated | — | — | Dense fallback |

For layers 0 and 9, expert coverage was insufficient in one or more splits. Layer 0 had experts 2 and 6 absent from calibration/validation; layer 9 had expert 7 absent from calibration and only two assignments in validation.

Layers 3 and 6 had complete coverage, but the best candidates smaller than dense FP16 were far outside the 5% validation budget. The rank-7 bases achieved nearly exact validation outputs, but were larger than dense FP16:

| Layer | Base rank 7 + residual rank 64 validation error | Factor/residual payload | Dense FP16 payload |
|---:|---:|---:|---:|
| 3 | 0.0168% | 5,856,880 bytes | 4,718,592 bytes |
| 6 | 0.0112% | 5,635,696 bytes | 4,718,592 bytes |

This is the expected storage/accuracy trade-off: the high-rank representation approaches exactness but does not compress; lower ranks save some storage but lose too much output accuracy.

### Interpretation

The selector behaved as intended:
- It did not promote a low-accuracy compressed candidate.
- It did not promote an under-covered layer.
- Dense fallback produced zero final-test error against the same dense reference.
- It used final-test data only after the candidate choice was frozen on validation; final-test coverage/error then formed a separate release gate.

The CPU timings for the dense fallback were approximately 1.96–2.17 ms per held-out layer batch. Since the chosen mode is dense fallback, this run does not demonstrate an acceleration or compression gain.

**Engineering decision:** keep the selector and dense fallback. Reject the current candidate set as an all-layer compressed w2 solution. The next work should improve the representation itself and investigate expert-specific fallback, not relax the error budget simply to force a compressed selection.

## Limits and next gates

This is a projection-level CPU research tool. It is not an end-to-end compressed-model inference engine. A candidate passing projection-output error is not by itself proof of perplexity preservation or task-quality preservation. No speedup claim is made unless selected execution beats the same-run dense grouped baseline after all representation and dispatch overheads.

Before promoting any candidate:
1. Inspect each layer's report and per-expert coverage.
2. Confirm final-test error and coverage gates pass independently.
3. Reject candidates that fail the configured error budget.
4. Extend to more diverse prompt corpora and more model layers.
5. Run the selected representation inside a complete model forward pass and compare held-out logits/perplexity.
6. Optimize kernels only for representations that pass accuracy and coverage gates.
