# Activation-Aware Adaptive Six-Axis Residual v0.1

**Date:** 2026-12-24  
**Branch:** `mf-npu/olmoe-expert-v1`  
**Backend:** NumPy CPU FP32 reference  
**Workload:** synthetic six-axis tensor `[8,8,6,6,4,4]`, CP rank 3 background plus sparse residual perturbations; calibration batch 64 and held-out batch 16.

## Hypothesis

Weight-magnitude residual selection is not necessarily aligned with neural output error. A residual block should be judged partly by how strongly it interacts with representative input activations.

For residual block `R[o_block, i_block]` and calibration activations `X[:, i_block]`, the selection score is:

`score = || R[o_block, i_block] @ X[:, i_block]^T ||_F`

This estimates the block's contribution to output error on the calibration distribution. The experiment compares it against plain Frobenius weight magnitude, at identical block budgets.

## Direct comparison

| Selection | Estimated payload | Storage reduction | Held-out projection error | Median projection |
|---|---:|---:|---:|---:|
| Weight magnitude | 9,508 B | 15.51× | 14.2853% | 2.439 ms |
| Activation-aware | 9,508 B | 15.51× | 10.7235% | 2.438 ms |

Activation-aware selection reduced held-out error by approximately **24.9%** in this synthetic distribution at the same estimated payload.

## Twenty-configuration sweep

The sweep covered two CP ranks (1, 2), two block shapes (4×4, 8×8), and five residual budgets (5%, 10%, 20%, 40%, 80%). The complete raw results are in `adaptive_20_config_sweep.json`.

Selected observations:

- Rank 2, 4×4 blocks, 5% budget: 56.54× estimated storage reduction with 21.15% projection error.
- Rank 2, 4×4 blocks, 20% budget: 15.51× reduction with 10.72% error.
- Rank 2, 4×4 blocks, 80% budget: 3.97× reduction with 6.62% error.

The sweep shows a clear storage/quality frontier. Smaller blocks can target localised residuals more precisely but incur more metadata overhead. Larger blocks reduce metadata but retain more irrelevant values.

## Tests and reproducibility

Three unit tests passed:
1. Activation-aware selection is no worse than magnitude selection within the test's tolerance on a deliberately nonuniform activation distribution.
2. Direct hybrid projection agrees with projection through the reconstructed hybrid tensor.
3. Invalid selection modes are rejected.

Run:

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest -v test_adaptive_six_axis_residual.py
OPENBLAS_NUM_THREADS=1 python benchmark_adaptive_six_axis_residual.py --output adaptive_cpu_report.json
python -m py_compile six_axis_braid.py adaptive_six_axis_residual.py test_adaptive_six_axis_residual.py benchmark_adaptive_six_axis_residual.py
```

## Limitations

- Synthetic CP background and injected residuals only; no Hugging Face checkpoint or MoE expert tensor was loaded.
- Calibration and test activations are generated from the same nonuniform distribution family. Distribution shift has not yet been tested.
- The INT4 payload is an estimate (two nibbles per byte plus per-block scale and coordinates); Python arrays are int8 and have additional object overhead.
- The Python per-block projection loop is not an accelerator kernel. CPU latency is not a speedup result.
- No CUDA, FPGA, hardware synthesis, training or end-to-end model quality validation.

## Next research gates

1. Test calibration distribution shift and outlier activation robustness.
2. Use per-output error budgets and a dense fallback for sensitive blocks.
3. Explore blockwise mixed rank, sparse residual and full-precision exceptions selected by measured activation error.
4. Implement contiguous packed nibble storage and vectorized block execution.
5. Validate on real MoE expert weights and recorded calibration activations before any deployment claim.
