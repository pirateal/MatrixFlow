# One-time real-checkpoint validation request

This marker triggers the dedicated CPU workflow
`.github/workflows/real-moe-checkpoint-validation.yml`.

The workflow downloads the public MIT-licensed
`FlameF0X/TinyMoE-100m-2x8-retrained` Safetensors checkpoint, then analyses
two real expert tensors for each of the three Mixtral-style projections
(`w1`, `w2`, `w3`) in layer 0. It uploads compact JSON reports.

This is a weight-structure experiment only. Its current activation inputs are
seeded Gaussian probes, not hidden states captured from model inference. It
does not claim perplexity preservation, model-quality preservation, or speedup.

Requested run: first real-checkpoint validation pass.

Second pass: balanced axes and rank-6 CP with 40 ALS iterations.

Third pass: compare balanced rank-6 six-axis CP with 4D MCLP on the same real expert weights.

Fourth pass: compare the 5D shared-expert basis across all eight experts, with top-2 routed projection probes.

Fifth pass: test an expert-axis decomposition, W[e] = mean(W) + sum_r A[e,r] B[r], across all eight real experts. This isolates cross-expert low-dimensional structure rather than assuming shared row/column tile bases. Triggered by commit `[real-checkpoint] test expert-axis low-rank basis`.

Re-trigger after wiring the expert-axis analyzer into the checkpoint workflow. Commit message: `[real-checkpoint] run expert-axis sweep`.

Sixth pass: include synthetic exact-recovery tests for the expert-axis factorization and rerun the real-checkpoint rank sweep against the final analyzer/test revision.

Final expert-axis pass: rank sweep capped at E-1 because centering removes one degree of freedom; synthetic tests verify exact low-rank recovery and rank bounds.

Seventh pass: include a direct factorized routed projection path (shared mean projection plus rank-weighted expert variation projections), rather than benchmarking only a reconstructed dense matrix. Validate it against the reconstructed reference before real checkpoint measurements.

Eighth pass: move the optional Safetensors import into the checkpoint execution path so the numerical factorization unit tests run in the minimal CPU environment without downloading checkpoint dependencies.

Ninth pass: install the small Safetensors dependency in the lightweight CPU test job because the checkpoint key-discovery module imports it; then run all factorization and direct-projection unit tests.

Tenth pass: clamp the rank sweep to E−1 for smaller user-selected expert subsets, so the CLI remains valid when --max-experts is below eight.

Eleventh pass: capture actual TinyMoE layer-0 MoE input activations and the model's own top-2 router choices/weights from a real Transformers forward pass. Evaluate expert-axis ranks on the captured trace for w1 and w3, while retaining clearly labeled synthetic probes for w2 until expert-specific gated intermediate activations are captured.

Thirteenth pass: capture prompt IDs, hold out prompts 8–11 from the activation-conditioned evaluation, and replace the gather-heavy dense timing baseline with grouped per-expert GEMMs that mirror sparse MoE dispatch. Validate grouped baseline equivalence against the batched reference.

Fourteenth pass: re-run the activation-conditioned residual experiment after adding matched warm-up and median timing for grouped dense dispatch, rank-2 EAD-only, and EAD-plus-residual paths. Record speed ratios only from the same process and held-out token batch.
