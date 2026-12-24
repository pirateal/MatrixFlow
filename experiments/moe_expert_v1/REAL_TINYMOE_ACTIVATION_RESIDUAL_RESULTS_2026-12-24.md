# TinyMoE activation-conditioned residual correction results

Date: 2026-12-24  
Checkpoint: `FlameF0X/TinyMoE-100m-2x8-retrained`  
Layer: 0; eight experts; projections w1 and w3  
Workflow: [real-checkpoint run 51540519881](https://github.com/pirateal/MatrixFlow/actions/runs/51540519881)

## Method

The base representation is rank-2 Expert-Axis Decomposition (EAD), stored with FP16 factors. For each expert, the residual output is calibrated from real layer-0 hidden activations. A low-rank output basis is extracted from the residual outputs, then a ridge map predicts the residual coefficients from the input activation. The least-squares fit is weighted by the actual router probability for each expert assignment.

- Calibration: prompts 0–7 (111 non-padding tokens).
- Held-out evaluation: prompts 8–11 (54 non-padding tokens).
- Residual ranks: 1, 2, 4, 8, 16.
- All reported errors compare routed projection output with the dense FP32 expert-bank reference.
- Storage counts FP16 EAD factors plus FP16 per-expert residual maps/bases; dense baseline is FP16 weights.

## Held-out results

| Projection | Rank-2 EAD only | Residual rank 1 | Residual rank 4 | Residual rank 16 |
|---|---:|---:|---:|---:|
| w1 | 2.178% | 1.567% | **1.411%** | 1.309% |
| w3 | 4.061% | 2.802% | **2.473%** | 2.279% |

Rank-4 residual correction reduces held-out error by approximately 35.2% for w1 and 39.1% for w3 versus rank-2 EAD alone. Increasing residual rank to 16 improves error further, but adds storage with diminishing returns.

## Storage trade-off

| Residual rank | Total FP16 bytes | Reduction vs dense FP16 |
|---:|---:|---:|
| 1 | 1,783,328 | 2.65× |
| 2 | 1,794,848 | 2.63× |
| 4 | 1,817,888 | 2.60× |
| 8 | 1,857,056 | 2.54× |
| 16 | 1,930,784 | 2.44× |
| Dense FP16 | 4,718,592 | 1.00× |

Rank 4 is a reasonable initial balance: it gives most of the measured error reduction while retaining about 2.60× storage reduction.

## Calibration coverage limitation

The training assignments were highly uneven: expert 7 received 111 assignments, expert 0 received 58, expert 4 received 25, expert 5 received 22, expert 3 received 5, expert 1 received 1, and experts 2 and 6 received none. The average router weights were heavily concentrated in the first-choice expert.

Consequently, this experiment demonstrates that activation-conditioned residual correction can improve the observed held-out projection outputs, but it does not establish broad expert coverage. The unobserved experts receive no learned residual correction and fall back to the EAD base. A larger and more diverse prompt set is required before treating these results as representative.

## Timing interpretation

The first run recorded corrected-path CPU timing but did not record dense and base-only timings in the same timed loop. A follow-up workflow revision adds warm-up and matched repeated measurements for dense grouped-expert dispatch, EAD-only, and EAD-plus-residual paths. No speedup claim is made from the first run.

## Decision

**Keep the method as a promising MatrixFlow NPU candidate.** The key result is not that every expert weight is reconstructed accurately; it is that a compact shared base plus a small activation-conditioned residual substantially improves the outputs that the model actually uses.

Next gates:
1. Re-run matched CPU timing for dense, EAD-only and residual-corrected paths.
2. Capture a larger prompt set that activates every expert and broadens router weights.
3. Add w2 capture using the expert-specific gated intermediate activations.
4. Test multiple layers and measure end-to-end logits/perplexity or generation quality.
5. Only then build a fused SIMD/CUDA kernel and measure real throughput.

This is an offline projection-level experiment, not a full compressed-model inference result.
