# Axis-Braided Tucker Feedback (ABTF) v0.1 — CPU report

**Branch:** `mf-npu/olmoe-expert-v1`  
**Backend:** NumPy CPU, FP32  
**Workload:** synthetic 4D weight tensor `[16, 16, 8, 8]`, batch 8  
**Tucker ranks:** `[4, 4, 4, 4]`

## Hypothesis

A neural projection can be treated as a four-axis lattice:
`W[out_cell, in_cell, out_local, in_local]`.
Compress the four modes independently with a Tucker core, contract the two input axes first, then mix the latent core and expand over output axes. Add a bounded multiplicative cross-axis term from coarse summaries and a local recurrent state.

This differs from merely stacking layers: the input-cell and local-feature axes jointly form a compact latent plane before the core interaction. The nonlinear braid explicitly couples their coarse summaries back into fine output cells.

## Measured results

| Metric | Result |
|---|---:|
| Dense FP32 weight storage | 65,536 bytes |
| Tucker factors + core | 1,792 bytes |
| Stored fraction | 2.734% |
| Storage reduction | 36.57x |
| Weight reconstruction relative L2 error | 5.86% |
| Projection output relative L2 error | 7.40% |
| Random full-rank control weight error | 98.56% |
| Dense NumPy median projection | 0.0333 ms |
| Tucker NumPy median projection | 0.1090 ms |
| Feedback max absolute state after 20 steps | 0.999999 |

## Interpretation

- The representation is compact on this deliberately structured synthetic tensor.
- The random full-rank control fails badly at the same rank. The compression is conditional on exploitable multilinear structure; it is not universal lossless expansion.
- The unfused Tucker reference is about 3.27x slower than dense NumPy for this small CPU workload. No compute speedup is demonstrated.
- The feedback state remains bounded in this test. Stability for trained weights, larger gains and long sequences remains unproven.
- The measured compression counts FP32 factor/core payload only. It excludes metadata, alignment, allocator overhead and any residual needed to meet a target error.

## Implementation

- `axis_braided_lattice.py`: HOSVD/Tucker fitting, reconstruction, direct latent contraction and nonlinear recurrent cell.
- `test_axis_braided_lattice.py`: exact full-rank projection, approximation/storage, feedback and invalid-shape tests.
- `benchmark_axis_braided_lattice.py`: dense-vs-lattice timing plus random full-rank control.
- `abtf_cpu_report.json`: machine-readable measurements.

## Reproduction

```bash
python -m unittest -v test_axis_braided_lattice.py
python benchmark_axis_braided_lattice.py --shape 16,16,8,8 --rank 4 --batch 8 --output abtf_cpu_report.json
python -m py_compile axis_braided_lattice.py test_axis_braided_lattice.py benchmark_axis_braided_lattice.py
```

## Next gates

1. Add a residual path with a measured error/storage budget; do not assume low rank is adequate.
2. Train/calibrate the cross-axis gate against real activation samples from a pretrained expert.
3. Compare rank allocation per axis instead of forcing equal ranks.
4. Batch contractions and benchmark against optimized BLAS before designing CUDA kernels.
5. Evaluate INT4/FP4 factor and residual quantization only after FP32 accuracy baselines are stable.

**Scope:** synthetic CPU proof-of-concept only. No Hugging Face weights, user hardware, GPU or physical clockless circuit were tested.
