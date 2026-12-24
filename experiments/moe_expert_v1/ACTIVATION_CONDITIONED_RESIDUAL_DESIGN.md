# Activation-conditioned residual correction

## Hypothesis

A low-rank expert-axis base captures common structure across experts but can leave a large weight-space residual. Instead of storing a full per-expert residual, learn how that residual appears on the model's actual activation distribution.

For expert e, let W0_e be the rank-2 EAD reconstruction and R_e = W_e - W0_e. On calibration activations X_e, compute residual outputs Y_e = X_e R_e^T. Fit a compact correction:

\[
\widehat{Y}_e=X_eB_eU_e^T,
\]

where U_e is a rank-q output basis learned from the SVD of router-weighted residual outputs, and B_e maps input activations into that basis. Fit the ridge regression with router weights g(t,e), minimizing

\[
\sum_t g_{t,e}\|X_tB_eU_e^T-Y_{t,e}\|_2^2+\lambda\|B_e\|_F^2.
\]

This prioritizes errors on high-confidence expert routes. The stored correction costs approximately 2q(d_in+d_out) bytes per expert in FP16, in addition to the shared EAD base.

## Evaluation protocol

- Use actual layer-0 activations and top-2 routes captured from the TinyMoE forward pass.
- Calibrate on prompts 0–7 only.
- Evaluate on prompts 8–11 only.
- Compare rank-2 EAD alone against residual ranks 1, 2, 4, 8 and 16.
- Report held-out routed output error, storage, expert coverage and reference CPU latency.
- Keep w1 and w3 separate; w2 requires expert-specific gated intermediate activations and is not covered by this trace.

## Interpretation gate

A correction is useful only if it reduces held-out error, not merely calibration error. If high residual ranks improve training but not held-out output, that is evidence of overfitting. If a small correction rank substantially improves held-out error while retaining a meaningful storage advantage, retain the representation for a second evaluation with more prompts and deeper layers.

This is not yet a complete compressed-model inference path: router/expert dispatch, activation functions, normalization and downstream token quality remain to be validated. CPU Python timings do not predict native SIMD or CUDA performance.
