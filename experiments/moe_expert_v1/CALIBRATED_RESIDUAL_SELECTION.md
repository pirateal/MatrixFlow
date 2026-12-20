# Calibration-Aware Residual Selection for the 5D Expert Lattice

## Why this is needed

The shared expert lattice stores a compact base representation. A residual
restores information the shared bases do not represent. A raw magnitude
ranking is not necessarily the best way to spend the residual memory budget:
a large weight tile can have little effect when the model rarely activates
its input features, while a smaller tile can dominate the actual output.

This experiment connects the existing activation-aware and
quantization-aware residual research to the 5D shared-expert lattice planner.

## Three selection metrics

For residual block R[e,r,c] and calibration activation x:

1. **Energy:** rank by ||R[e,r,c]||_F^2. This ignores activation statistics.
2. **Activation-aware:** rank by E_x ||R[e,r,c] x_c||_2^2. This estimates
   expected output contribution over calibration activations.
3. **Quantization-aware:** rank by
   E_x[||R[e,r,c]x_c||_2^2 - ||(R[e,r,c]-Q4(R[e,r,c]))x_c||_2^2].
   This estimates how much output-error energy is removed by storing the
   INT4-quantized residual tile rather than omitting it.

The quantization-aware metric can be negative for an unhelpful tile. The
planner ranks by the actual score and evaluates candidate plans on the
calibration outputs before accepting them.

## Planner acceptance gates

The function build_calibrated_sparse_residual_plan builds candidates from a
shared 5D lattice base plus selected signed-INT4 residual tiles. It evaluates:

- relative weight reconstruction error;
- calibration-output relative L2 error against the original dense expert bank;
- calibration-output error of a full signed-INT4 baseline;
- total storage including lattice base and sparse residual metadata.

A hybrid plan is accepted only if it satisfies both configured error limits,
the configured improvement over the full-INT4 calibration baseline, and the
storage budget. If no candidate satisfies the gates, the planner returns a
full INT4 fallback. This is deliberately conservative.

Calibration inputs may be:

- [samples, in_features] when the same calibration vectors apply to all
  experts; or
- [experts, samples, in_features] for expert-specific activation samples.

Optional sample weights may be [samples] or [experts, samples].

Example:

    plan = build_calibrated_sparse_residual_plan(
        expert_weights, lattice, calibration_inputs,
        selection_metric="quantization",
        max_relative_error=0.10,
        max_calibration_output_error=0.04,
        min_calibration_improvement_vs_int4=0.05,
        max_storage_fraction_of_fp16=0.75,
    )

The resulting SparseResidualPlan records the selection metric, selected
weight-space error, calibration-output error, full-INT4 calibration-output
error, storage and fraction of positive selection score captured by the
stored blocks.

## Inference

The plan reuses the existing sequence-aware inference path:

    output = multi_expert_sparse_residual_forward(
        inputs, expert_indices, plan, routing_weights
    )

The residual is stored as packed signed INT4 blocks with row/group scales.
Only residual blocks belonging to selected experts are fetched by the
reference inference function. The planner itself is an offline preparation
step; it does not score residual tiles on every inference token.

## Integration with MatrixFlow compute fabric

This residual planner addresses a different level of work reduction from
the unified recurrent fabric's cell selector and event queue:

- residual selection chooses which correction weights are stored;
- feature-cell selection chooses which input cells are evaluated for a
  particular message;
- event scheduling chooses which recurrent nodes must be updated.

They can eventually share a cost model and memory scheduler, but the three
decisions must remain independently observable. A residual omitted at model
preparation time cannot be recovered by a later event; the quality checks
therefore happen before the plan is accepted.

## Current validation and limitations

The CPU tests use a controlled synthetic expert bank where only one input
cell is active in calibration while other residual cells contain larger
weight magnitudes. This checks that activation/quantization-aware ranking can
prefer useful tiles over large but inactive tiles. It is a mechanism test,
not pretrained OLMoE validation.

For real model use, the calibration vectors must come from representative
hidden states at the exact projection input (gate, up or down). Calibration
must cover the prompt/sequence and routing distribution that matters for the
target workload. Weight-space error alone is insufficient.

The planner is an offline Python implementation. Its loops, tensor dispatch,
and per-tile scoring are not inference-kernel speed claims. The next hardware
step is to export selected block coordinates and scales into contiguous
metadata, then measure the residual gather and contraction cost in a fused
CPU/CUDA kernel.
