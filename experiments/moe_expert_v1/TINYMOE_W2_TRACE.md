# TinyMoE expert-specific w2 activation trace

**Branch:** `mf-npu-w2-activation-trace-v1`  
**Target checkpoint:** `FlameF0X/TinyMoE-100m-2x8-retrained`  
**Model family:** Mixtral sparse MoE, 8 local experts, top-2 routing  
**Execution target:** CPU reference on GitHub Actions

## Why w2 needs a different trace

For each routed expert (e), the Mixtral MLP computes:

[
h_e(x) = operatorname{SiLU}(W_{1,e}x) odot W_{3,e}x
]

and then applies:

[
y_e(x) = W_{2,e}h_e(x).
]

The inputs to (W_1) and (W_3) are the shared MoE block input. The input to (W_2) is the expert-specific gated intermediate (h_e(x)). It is therefore incorrect to reuse the common hidden-state trace as the w2 calibration input.

This branch adds pre-hooks to the actual `w2` linear modules for all eight expert instances. It stores the gated intermediate supplied to each expert's w2 projection, together with the exact expert/token/prompt/top-k-slot/router-weight association.

## Dispatch-order correctness

The capture implementation is aligned to the pinned Transformers 4.55.0 Mixtral implementation. The sparse block forms an expert mask with axes `[expert, top_k_slot, flattened_token]` and obtains the expert's input rows using `torch.where` over the slot-major mask. This means each expert receives assignments in **top-k slot order, then token order**.

The trace helper independently reconstructs that ordering from the router indices and checks that the number of rows observed by each expert's w2 pre-hook equals the number of assignments dispatched to that expert.

Mixtral also dispatches padded positions through its expert block. The capture validates these padded rows as part of the hook ordering/count contract, then removes them from the saved valid-token trace using a token-ID sentinel of `-1`. Padding is not counted as evaluation data.

## Trace schema v2

The compressed NPZ file contains:

| Array | Shape | Meaning |
|---|---|---|
| `activations` | [valid tokens, hidden width] | Shared MoE input; for w1/w3 traces |
| `expert_indices` | [valid tokens, top-k] | Router top-k expert IDs |
| `routing_weights` | [valid tokens, top-k] | Top-k renormalized router weights |
| `prompt_ids` | [valid tokens] | Source prompt index |
| `w2_activations` | [valid assignments, intermediate width] | Actual expert-specific w2 inputs |
| `w2_expert_ids` | [valid assignments] | Expert for each w2 row |
| `w2_token_ids` | [valid assignments] | Global valid-token ID |
| `w2_prompt_ids` | [valid assignments] | Source prompt index |
| `w2_top_k_slots` | [valid assignments] | Router top-k slot |
| `w2_routing_weights` | [valid assignments] | Router weight for the assignment |

The sidecar JSON records schema version, model/layer, prompt/token counts, per-expert assignment counts, intermediate width, source descriptions and the NPZ SHA-256 checksum.

## Reproduction

The dedicated workflow `.github/workflows/matrixflow-moe-w2-trace-v1.yml` has two gates:

1. CPU-only unit tests for slot-major dispatch alignment, prompt/token metadata, missing/extra hook rows, padding removal and the w2 grouped/dense/factorized projection analysis.
2. An optional real-checkpoint job which downloads the public checkpoint, captures the w2 trace and runs the held-out analysis.

The real-checkpoint push trigger is intentionally explicit: a commit message containing `[real-checkpoint]` enables the CPU checkpoint job after the unit-test job passes.

The current real-run configuration captures 32 fixed prompts at layer 0, max sequence length 96, batch size 2 and two CPU threads. This is a controlled engineering probe, not a representative language evaluation corpus.

## w2 held-out analysis

`analyze_w2_activation_residual.py` consumes the expert-specific trace and the actual w2 expert matrices. It:

- Splits prompt IDs 0–23 for calibration and 24–31 for held-out evaluation.
- Applies each expert's w2 matrix to that expert's captured gated activations.
- Weights each assignment by its actual normalized router weight and aggregates the top-2 contributions back into token outputs.
- Compares dense grouped-expert projection, direct expert-axis factorized projection and factorized projection plus a fitted activation-conditioned residual.
- Reports held-out token-output error, storage bytes, CPU medians and per-expert calibration/held-out assignment counts.

An expert is marked validated only when it has at least four assignments in both splits. Missing/under-sampled experts are reported explicitly; they are not silently treated as validated. `coverage_complete` is an explicit report field.

## First real-checkpoint layer-0 result — 2026-12-25

The CPU real-checkpoint workflow completed successfully on commit
`2ffc2df4ed2a27051ef75f4b547baa0e53616952`:

[GitHub Actions run #51742544125](https://github.com/pirateal/MatrixFlow/actions/runs/51742544125)

The uploaded artifact is
[`matrixflow-tinymoe-w2-activation-trace`](https://github.com/pirateal/MatrixFlow/actions/runs/51742544125/artifacts/17831278253)
(about 3.17 MB, 30-day retention). It contains the NPZ trace and the w2
analysis report.

Configuration: 32 fixed prompts, layer 0, prompts 0–23 for calibration and
24–31 for held-out evaluation, all eight w2 matrices, top-2 routes, base rank
2 and residual ranks 1/2/4/8/16.

| Residual rank | Held-out token-output error | Storage reduction vs dense FP16 | Dense grouped median | Corrected median |
|---:|---:|---:|---:|---:|
| 1 | 4.110% | 2.649× | 1.559 ms | 3.177 ms |
| 2 | 3.936% | 2.632× | 1.497 ms | 3.188 ms |
| 4 | 3.796% | 2.599× | 1.515 ms | 3.214 ms |
| 8 | 3.602% | 2.538× | 1.500 ms | 3.252 ms |
| 16 | **3.419%** | 2.441× | 1.503 ms | 3.296 ms |

The dense FP16 w2 bank uses 4,718,592 bytes. At residual rank 16, the
factorized base plus residual uses 1,933,088 bytes. The rank-16 result reduces
the held-out token-output error from 4.748% for the base-only representation
to 3.419%.

**The current CPU reference path is slower, not faster.** The corrected
rank-16 path took about 3.30 ms versus 1.50 ms for grouped dense projection on
the same held-out assignment batch. That is roughly 2.2× slower. This result
supports a storage/approximation trade-off only; it does not support a CPU
acceleration claim.

### Expert coverage

Only four of the eight experts met the minimum of four routed assignments in
both the calibration and held-out prompt splits:

| Expert | Calibration assignments | Held-out assignments | Status |
|---:|---:|---:|---|
| 0 | 189 | 73 | Validated on this probe |
| 1 | 3 | 1 | Under-sampled |
| 2 | 0 | 0 | Not observed |
| 3 | 7 | 0 | No held-out assignments |
| 4 | 67 | 26 | Validated on this probe |
| 5 | 61 | 22 | Validated on this probe |
| 6 | 0 | 0 | Not observed |
| 7 | 327 | 122 | Validated on this probe |

The report correctly sets `coverage_complete=false`. In particular, the
reported 3.419% aggregate held-out error must not be interpreted as validation
of every expert: experts 1, 2, 3 and 6 remain unvalidated. The residual path
has no learned correction for experts with insufficient calibration samples.

### Decision

Keep this as a promising **w2 activation-conditioned storage experiment**, not
as a production representation. The next experiment must expand and diversify
the prompt corpus, obtain adequate held-out assignments for every expert,
evaluate multiple layers, and verify full-model output/logit quality. A fused
SIMD/CUDA implementation is justified only after those accuracy and coverage
gates pass.

## Four-layer real-checkpoint comparison — 2026-12-25

The follow-on workflow captured layers **0, 3, 6 and 9 in one pretrained CPU
forward pass**, using the same 32 prompts and the same calibration/held-out
split. All four traces passed router-to-hook assignment checks, all four
analyzers completed, and the workflow uploaded the four traces and reports:

[GitHub Actions multi-layer run #51743033957](https://github.com/pirateal/MatrixFlow/actions/runs/51743033957)  
[Artifact: four-layer TinyMoE w2 traces and reports](https://github.com/pirateal/MatrixFlow/actions/runs/51743033957/artifacts/17831418341)  
**Artifact size:** approximately 12.5 MB; 30-day retention.

### Rank-16 held-out result

| Layer | Base-only held-out output error | Rank-16 corrected held-out error | Storage reduction vs dense FP16 | Dense grouped median | Corrected median | Coverage |
|---:|---:|---:|---:|---:|---:|---|
| 0 | 4.748% | **3.418%** | 2.441× | 0.829 ms | 2.260 ms | Incomplete |
| 3 | 85.858% | 54.102% | 2.286× | 0.964 ms | 1.868 ms | Complete |
| 6 | 88.708% | 38.295% | 2.291× | 0.967 ms | 1.880 ms | Complete |
| 9 | 77.177% | 35.227% | 2.327× | 0.913 ms | 1.827 ms | Incomplete |

The current factorized-plus-residual CPU reference is slower than the grouped
dense reference at every layer in this table. The measured corrected path is
approximately 1.9–2.7× slower, depending on layer. These timings are CPU
reference timings for the tested assignment batch, not a hardware-kernel
comparison.

### Router assignment distribution

Each layer has 449 valid tokens and two routed assignments per token (898
assignments total). Counts below are ordered by expert ID 0 through 7.

| Layer | Assignment counts by expert (0,1,2,3,4,5,6,7) | Coverage result |
|---:|---|---|
| 0 | 262, 4, 0, 7, 93, 83, 0, 449 | Experts 1, 2, 3, 6 under-sampled |
| 3 | 160, 46, 76, 98, 76, 139, 130, 173 | All 8 experts validated |
| 6 | 241, 45, 59, 23, 216, 235, 40, 39 | All 8 experts validated |
| 9 | 59, 397, 146, 36, 31, 44, 185, 0 | Expert 7 not observed |

### Engineering decision

Do **not** promote rank-2 expert-axis base plus residual rank 16 as a
uniform all-layer w2 representation.

- Layer 0 is the only tested layer with low held-out output error, but its
  coverage is incomplete.
- Layers 3 and 6 have complete expert coverage, yet the corrected output
  errors remain 54.1% and 38.3%. The current representation is rejected for
  these layers under any tight output-error contract.
- Layer 9 has high error and one expert absent from the probe.

The next implementation should be a **layer-adaptive MatrixFlow representation
selector** with explicit error budgets. It should sweep larger expert-axis
base ranks (for example 2/4/6/7) and larger activation-residual ranks, but
retain dense FP16 or another measured fallback whenever the held-out error
limit is not met. A representation that saves storage but fails output
accuracy must not be selected for inference. Any later CUDA/SIMD work should
target only layer/configuration regions that pass the held-out accuracy gate.

## Interpretation limits

This is an offline projection-level CPU experiment. It is not end-to-end compressed-model inference, language-model quality/perplexity evaluation or a fused CPU/CUDA performance claim. The 32-prompt trace is deliberately small; even if all experts are observed, it is not a substitute for a held-out corpus. A later stage must evaluate multiple layers and use the resulting representation inside a full forward pass before making model-quality or inference-speed claims.
