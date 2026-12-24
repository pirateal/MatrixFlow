# Hybrid Six-Axis CP + Sparse INT4 Residual v0.1

**Date:** 2026-12-24  
**Branch:** `mf-npu/olmoe-expert-v1`  
**Backend:** NumPy CPU, FP32 reference  
**Workload:** synthetic six-axis tensor `[8,8,6,6,4,4]`, batch 8; CP rank 2; residual selection 25%; block size 8×8.

## Hypothesis

A single low-rank decomposition may miss localized structure in expert weights. Use a hybrid representation:

1. Six-axis CP factors represent the broad multilinear structure.
2. Flatten output axes and input axes into a matrix view.
3. Rank residual blocks by Frobenius norm.
4. Keep a selected fraction of blocks and quantize each block to signed INT4 with one FP32 scale.
5. Apply the CP projection and sparse residual correction directly, without rebuilding the dense tensor.

The output/input flattening order is explicitly `[O0,O1,O2] × [I0,I1,I2]`. The source retains the original six-axis tensor ordering at its public boundary.

## Recorded CPU results

| Metric | Result |
|---|---:|
| Dense FP32 weight payload | 147,456 bytes |
| Hybrid estimated payload | 6,624 bytes |
| Estimated storage ratio | 22.26× |
| CP base reconstruction error | 96.15% |
| Hybrid reconstruction error | 23.84% |
| Hybrid projection error | 25.41% |
| Dense NumPy median projection | 0.0943 ms |
| Hybrid NumPy median projection | 0.8726 ms |
| Residual blocks selected | 144 |

The benchmark used a rank-3 CP background plus small sparse perturbations, while fitting a rank-2 CP base. The residual reduces reconstruction error substantially but does not make this low-rank setting accurate enough for model deployment.

## Interpretation and limitations

- The hybrid mechanism can recover localized error that a low-rank base misses.
- In this run, estimated payload is about 4.49% of dense FP32 storage. The estimate counts two INT4 values per byte, one FP32 scale and two INT32 coordinates per block, plus FP32 CP factors.
- The actual Python object representation stores quantized values in int8 arrays. The reported packed-INT4 size is a serialization/hardware-format estimate, not resident Python memory.
- The hybrid NumPy projection is about 9.25× slower than dense NumPy here. The per-block Python loop is intentionally a correctness prototype, not a fused implementation.
- The 23.84% reconstruction error and 25.41% projection error are too large for an acceptable model-weight approximation without additional rank, residual budget, calibration or fallback.
- Synthetic data only; no Hugging Face expert weights, activation calibration, CUDA kernel or end-to-end model evaluation.

## Reproduction

```bash
OPENBLAS_NUM_THREADS=1 python -m unittest -v test_hybrid_six_axis_residual.py
OPENBLAS_NUM_THREADS=1 python benchmark_hybrid_six_axis_residual.py --shape 8,8,6,6,4,4 --rank 2 --batch 8 --keep-fraction 0.25 --iterations 80 --output hybrid_cpu_report.json
python -m py_compile six_axis_braid.py hybrid_six_axis_residual.py test_hybrid_six_axis_residual.py benchmark_hybrid_six_axis_residual.py
```

## Next steps

1. Select residual blocks by activation-weighted output error, not only weight Frobenius norm.
2. Sweep rank, block dimensions and residual budget to produce a Pareto curve.
3. Add an exact dense fallback for layers whose hybrid approximation fails a calibration threshold.
4. Pack INT4 nibbles in an actual serialized format and measure real storage.
5. Replace Python block loops with a vectorized CPU kernel, then compare with optimized dense BLAS.
6. Evaluate on real transformer expert matrices and captured activations before considering CUDA.
