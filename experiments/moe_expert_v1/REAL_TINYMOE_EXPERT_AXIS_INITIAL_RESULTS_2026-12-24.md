# TinyMoE Expert-Axis Decomposition: initial real-weight results

Date: 2026-12-24  
Checkpoint: `FlameF0X/TinyMoE-100m-2x8-retrained`  
Layer: 0; all eight experts; projections `w1`, `w2`, `w3`  
Workflow: [CPU analysis run 51538064852](https://github.com/pirateal/MatrixFlow/actions/runs/51538064852)

## Result

The centered expert-axis SVD was evaluated at ranks 0, 1, 2, 4, 6 and 7.
Rank 7 is the maximum independent centered rank for eight experts.

| Projection | Rank 1 error | Rank 2 error | Rank 4 error | Rank 6 error | Rank 7 error |
|---|---:|---:|---:|---:|---:|
| w1 | 85.19% | 77.28% | 59.49% | 34.06% | 0.03% |
| w2 | 85.17% | 77.21% | 59.33% | 34.03% | 0.03% |
| w3 | 85.07% | 77.19% | 59.49% | 34.06% | 0.03% |

These are relative weight reconstruction errors. On seeded Gaussian routed
probes, rank-6 output errors were also high (approximately 35–41%). The rank-7
representation nearly reproduces the original bank, but its storage is
essentially the same as dense FP16.

## Storage trade-off

The measured factor storage ratios versus dense FP16 were approximately:

| Rank | FP16 storage reduction |
|---:|---:|
| 0 (shared mean only) | 8.00× |
| 1 | 4.00× |
| 2 | 2.67× |
| 4 | 1.60× |
| 6 | 1.14× |
| 7 | 1.00× |

The low ranks save memory by discarding too much expert-specific information.
The near-exact rank requires all seven centered expert-variation modes and
provides no useful storage reduction. The CPU timing from this first pass was
not a fair direct-kernel comparison; the subsequent analyzer now times the
factorized routed computation itself and compares it with a chunked dense
reference.

## Interpretation

This particular expert-axis linear subspace is not a useful standalone
compression method for these three layer-0 expert banks. The similar errors
across w1/w2/w3 reinforce that this is not an isolated projection anomaly.

The pairwise cosine values of centered expert vectors are around -0.13 to
-0.16. Because the vectors are mean-centered, negative pairwise cosines are
partly a geometric consequence of centering; they must not be interpreted as
evidence of a useful shared basis.

## Next experiment: activation-conditioned evaluation

Weight-space error is not the final inference metric. The workflow now adds a
real forward pass through the pretrained TinyMoE model, captures layer-0 MoE
input hidden states and the model's actual router top-2 choices/weights, then
evaluates w1 and w3 EAD projections on those traces. This tests whether the
real token distribution occupies a smaller useful subspace than arbitrary
weight-space reconstruction suggests.

The captured trace comes from a small fixed set of text prompts. It is a
model-derived activation/routing probe, not a representative corpus or
end-to-end perplexity evaluation. The w2 projection still uses synthetic
probes in this pass because its input is the expert-specific gated
intermediate activation, not the common MoE block input.

## Decision

Do not promote EAD as a production representation yet. Keep it as a
candidate in the adaptive selector only if activation-conditioned error and
direct-kernel timing show a useful region. Otherwise move toward selective
residuals, token-conditioned routing-aware bases, or a hybrid per-expert
representation.
