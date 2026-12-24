# Multi-Profile Activation Calibration Under Distribution Shift

**Date:** 2026-12-24  
**Backend:** NumPy CPU FP32  
**Workload:** synthetic six-axis CP background with sparse residuals; rank 2, 4×4 blocks, 20% residual budget.

## Question

Activation-aware selection improved error on its calibration distribution, but can it overfit when activation statistics change? This experiment compares single-profile activation selection, multi-profile activation selection, and weight-magnitude selection. All use the same CP rank, block shape and residual block budget.

## Held-out projection error

| Evaluation profile | Single-profile activation | Multi-profile activation | Weight magnitude |
|---|---:|---:|---:|
| Matched profile A | 3.77% | 4.52% | 5.03% |
| Reversed profile B | 6.84% | 4.13% | 4.26% |
| Uniform profile | 7.15% | 5.60% | 5.21% |

Multi-profile calibration reduced error on the reversed profile by **39.6%** relative to single-profile activation selection. It gives up some matched-profile accuracy, which is the expected robustness trade-off. On the uniform profile, weight magnitude remains slightly better than multi-profile calibration.

## Interpretation

A calibration-aware residual selector can overfit the activation distribution. The architecture should not blindly optimise one calibration batch. It should calibrate over a representative mixture of operating profiles, optimise a worst-case or percentile error across profiles, or retain a dense/high-precision fallback for regions whose importance changes under distribution shift.

The useful finding is not that activation-aware selection is always superior. It is that the selection policy should be matched to expected deployment distributions, with a robust multi-profile mode available when those distributions are uncertain.

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 python benchmark_activation_distribution_shift.py
OPENBLAS_NUM_THREADS=1 python -m unittest -v test_activation_distribution_shift.py
```

Four combined tests across the adaptive selector and distribution-shift stress test passed.

## Limits

Synthetic weights and synthetic activation profiles only. No model checkpoint, real activation trace, CUDA, or end-to-end inference validation.
