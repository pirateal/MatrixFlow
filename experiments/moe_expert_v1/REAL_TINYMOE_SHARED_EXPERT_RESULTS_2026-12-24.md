# Real TinyMoE 5D shared-expert lattice results — 2026-12-24

## Test

Checkpoint: `FlameF0X/TinyMoE-100m-2x8-retrained` (8 experts, layer 0).
The experiment stacked all eight expert matrices for each of `w1`, `w2`,
and `w3`, then fitted shared row/column tile bases with 64×128 tiles and
rank 8×8. It evaluated the selected top-2 routed projection against dense
weights using seeded Gaussian activations and seeded random routes.

Workflow: [GitHub Actions run 51536595720](https://github.com/pirateal/MatrixFlow/actions/runs/51536595720).

## Results

| Projection | Shared-base relative error | Selected mode | Routed output relative error | Storage vs FP16 | Dense CPU ms | Selected CPU ms |
|---|---:|---|---:|---:|---:|---:|
| w1 | 98.55% | INT4 fallback | 11.87% | 3.88× smaller | 9.27 | 7.93 |
| w2 | 98.27% | INT4 fallback | 11.71% | 3.88× smaller | 9.11 | 9.37 |
| w3 | 98.54% | INT4 fallback | 11.88% | 3.88× smaller | 9.41 | 7.98 |

Each bank stores 1,216,512 bytes versus 4,718,592 bytes for FP16. The shared
lattice base was discarded for every projection: its reconstruction error
was too high, and the selected representation was ordinary groupwise INT4.
The measured CPU timings are mixed; this is not evidence of a general speedup.

## Interpretation

The current shared-row/shared-column 5D hypothesis does not describe these
real expert banks at the tested tile/rank configuration. The failure is
informative: the experts do not share a useful low-rank spatial basis under
this decomposition, even though INT4 remains a compact fallback.

This does **not** rule out all cross-expert structure. The next experiment
moves the shared axis: model each expert as a point in an expert subspace,

`W[e] = mean(W) + Σᵣ A[e,r] B[r]`.

This expert-axis factorization can discover correlated expert variation
without forcing the same row/column tile bases. It will be measured at several
ranks against dense FP16 and INT4 baselines.

## Limits

- Real pretrained weight tensors were loaded from the checkpoint.
- Inputs are seeded Gaussian probes, not captured hidden states.
- Expert routes are random top-2 selections, not the model router.
- This is a CPU/PyTorch reference experiment, not a fused SIMD or CUDA kernel.
- No perplexity, task-quality, or end-to-end generation result is claimed.
