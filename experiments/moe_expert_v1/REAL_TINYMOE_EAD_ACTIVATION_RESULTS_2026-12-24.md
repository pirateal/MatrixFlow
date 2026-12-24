# TinyMoE Expert-Axis Decomposition: actual activation/router probe

Date: 2026-12-24  
Checkpoint: `FlameF0X/TinyMoE-100m-2x8-retrained`  
Layer: 0; eight experts; w1 and w3  
Workflow: [real model trace run 51538903981](https://github.com/pirateal/MatrixFlow/actions/runs/51538903981)

## Capture

The workflow loaded the pretrained MixtralForCausalLM checkpoint with Transformers,
ran 12 fixed text prompts through the model, and captured the actual layer-0
MoE input activations plus router logits. Top-2 expert IDs and normalized
router weights were derived from those logits.

- Valid token activations: 165
- Hidden width: 384
- Experts: 8
- Top-k: 2
- Mean router weight by slot: 0.973 / 0.027

The router selected expert 7 as the first-choice expert for all 165 captured
tokens. The second-choice assignments were expert 0: 89, expert 4: 34,
expert 5: 34, expert 3: 6, and expert 1: 2. Experts 2 and 6 were not selected
in this small prompt probe. This is a striking routing concentration, but the
sample is too small to conclude that the model is generally router-collapsed.

## Activation-conditioned result

| Projection | Rank 1 output error | Rank 2 output error | Rank 4 output error | Rank 6 output error | Rank 7 output error |
|---|---:|---:|---:|---:|---:|
| w1 | 4.94% | 2.14% | 1.74% | 0.81% | 0.02% |
| w3 | 7.18% | 3.96% | 2.16% | 1.48% | 0.02% |

For comparison, the rank-2 **weight-space** reconstruction error remained
about 77% for both projections. Yet on this captured activation/router probe,
the routed output error was only 2.14% for w1 and 3.96% for w3.

This is the key result: large weight-space error does not necessarily imply
equally large error on the model's observed input distribution. Rank 2 retains
about 2.67× storage reduction versus dense FP16, while rank 4 retains about
1.60×. Whether those trade-offs generalize is not yet established.

The direct factorized routed path agrees with the reconstructed-weight
reference to approximately 3×10⁻⁷ relative error, validating the algebraic
execution path for the tested factors.

## Important limitations

- This first activation result evaluates the same 12 prompts used to capture
  the trace; it is not held-out prompt validation.
- The routing distribution is highly concentrated on expert 7 for this small
  sample, which can make the factorization look more favourable than a
  balanced traffic distribution.
- w2 still uses synthetic activations and routes. Its inputs are the
  expert-specific gated intermediate activations, not the common MoE block
  input, so it needs a separate capture path.
- The first timing comparison used a gather-heavy reference and is not used
  to claim a speedup. A follow-up switches to grouped per-expert dense GEMMs
  matching sparse MoE dispatch and evaluates held-out prompts 8–11.
- No perplexity, generation-quality, or task-level improvement is claimed.

## Next decision gate

Keep EAD alive as an **activation-conditioned candidate**, not a general
weight compressor. The next run must show that the output-error benefit
survives held-out prompts and that the direct factorized path competes with a
fair grouped-expert dense baseline. If it passes, test a calibration-trained
activation subspace and residual correction; if it fails, reject the current
EAD configuration and retain only the useful activation-aware selection
principle.
