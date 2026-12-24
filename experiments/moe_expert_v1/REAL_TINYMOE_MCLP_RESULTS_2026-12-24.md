# Real TinyMoE checkpoint — 4D MCLP result

**Date:** 2026-12-24  
**Checkpoint:** `FlameF0X/TinyMoE-100m-2x8-retrained`  
**Workflow:** [CPU validation and real MCLP run 51536128865](https://github.com/pirateal/MatrixFlow/actions/runs/51536128865)  
**Artifact:** `matrixflow-real-tinymoe-cpu-reports`  
**Layer:** 0  
**Projections:** `w1`, `w2`, `w3`  
**Experts:** 0 and 1 per projection  
**MCLP geometry:** 64 x 128 tiles, rank 8 x 8, two alternating passes  
**Device:** GitHub Actions CPU

## Result

The workflow loaded real pretrained expert matrices and ran the existing 4D shared-basis MCLP decomposition, including its INT4 residual selection and dense/INT4 fallback. The base lattice did not capture enough structure. Every tested matrix fell back to plain groupwise INT4; the MCLP base and residual hybrid were not retained.

| Projection | Base-only relative error | Selected mode | Selected weight error | Random-probe output error | Storage vs FP16 | Dense median | Selected median |
|---|---:|---|---:|---:|---:|---:|---:|
| w1 | 95.997–96.342% | INT4 fallback | 11.694–11.770% | 11.365–11.657% | 3.879x smaller | 1.741–1.771 ms | 4.232–4.234 ms |
| w2 | 93.802–95.066% | INT4 fallback | 11.760–11.819% | 11.712–11.960% | 3.879x smaller | 1.718–1.758 ms | 4.247–4.279 ms |
| w3 | 96.057–96.342% | INT4 fallback | 11.722–11.723% | 11.549–11.613% | 3.879x smaller | 1.891–2.902 ms | 4.097–4.101 ms |

For each matrix, the selected storage was 152,064 bytes versus 589,824 bytes for FP16 weights. The fallback therefore provides a storage reduction, but its roughly 11.7% weight error is not a tight-accuracy representation. The current CPU path was also about 1.5–2.5x slower than the measured dense reference, depending on projection and timing noise.

## Interpretation

This result does **not** show that 4D MCLP is universally unsuitable. It shows that this tile/rank configuration (64 x 128, rank 8 x 8) failed on these real expert matrices. The raw MCLP base error was approximately 94–96%, so the basis/core representation captured very little of the matrix. The selector correctly refused to retain it and fell back to INT4.

The selected INT4 path is a useful compact fallback but currently loses too much numerical detail for a strict error budget, and the portable CPU implementation is not a fast low-bit kernel.

## Decision and next experiments

1. Do not promote rank-8 MCLP as an inference representation for these matrices.
2. Sweep tile geometry and ranks (for example 32 x 64 with ranks 8/16, and 64 x 128 with ranks 16/32) on the same checkpoint tensors.
3. Test a 5D shared-expert basis across all eight experts; cross-expert similarity may reveal structure not visible within one expert independently.
4. Compare base-only, base plus sparse residual, base plus INT4 residual and pure INT4 at equal storage budgets.
5. Capture real hidden states and router choices before making model-quality claims.
6. Optimize only candidates that meet a held-out output-error contract.

All activation inputs in this experiment were Gaussian probes. No model inference, perplexity test, or task-quality preservation is claimed.
