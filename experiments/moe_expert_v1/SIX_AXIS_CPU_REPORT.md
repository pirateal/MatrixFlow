# Six-Axis Cross-Braid CP Lattice v0.1 — CPU report

**Date:** 2026-12-24  
**Branch:** `mf-npu/olmoe-expert-v1`  
**Runtime:** Python 3.13.5, NumPy 2.3.5, Linux x86_64, single-threaded OpenBLAS setting  
**Backend:** NumPy CPU, FP32  
**Workload:** synthetic six-axis tensor `[O0,I0,O1,I1,O2,I2] = [8,8,6,6,4,4]`, batch 8, CP rank 3

## Hypothesis

Treat a projection weight as six interleaved axes:

`W[O0,I0,O1,I1,O2,I2]`

The CP lattice represents the six-axis weight as a sum of rank-one outer products. At inference, the three input axes contract into a small rank vector, and the three output axes expand that vector into the output tensor. This avoids reconstructing the dense six-axis weight.

A separate nonlinear cell adds a bounded cross-output braid and recurrent relaxation. The linear projection is kept separate so its approximation error can be measured independently from nonlinear state dynamics.

## Measured results

| Metric | Result |
|---|---:|
| Dense FP32 weight storage | 147,456 bytes |
| Six CP factors | 432 bytes |
| Stored fraction | 0.293% |
| Storage ratio | 341.33x |
| CP fit relative L2 error | 0.0000029% |
| Projection relative L2 error | 0.0000281% |
| Random full-rank control error, same rank | 99.665% |
| Dense NumPy median projection | 0.0721 ms |
| Six-axis NumPy median projection | 0.1305 ms |

The low-rank tensor was generated from rank-3 CP factors, so this is an exact-structure recovery experiment, not evidence that arbitrary neural weights compress 341x. The random full-rank control is deliberately included to show that the same rank is not generally sufficient.

## Interpretation

- The direct six-axis contraction is numerically consistent with dense contraction on the structured test.
- The parameter reduction is large when the tensor truly has low CP rank.
- The random control fails almost completely at rank 3. A real-weight path needs rank selection, calibration and a residual/fallback mechanism.
- The NumPy factorized projection is about 1.81x slower than dense NumPy in this small benchmark. The current implementation is not a CPU speedup.
- A CUDA implementation may benefit from avoiding dense weight reads, but the factor reductions, memory coalescing and rank parallelism must be measured in a fused kernel. CPU correctness alone does not prove GPU speed.
- The recurrent nonlinear cell passed bounded-state tests, but no trained neural-network quality evaluation has been performed.

## Implementation

- `six_axis_braid.py`: CP-ALS fitting, reconstruction, direct six-axis contraction and nonlinear recurrent cell.
- `test_six_axis_braid.py`: five tests covering CP recovery, projection correctness, storage, random control, feedback and invalid inputs.
- `benchmark_six_axis_braid.py`: dense-versus-factorized timing and random full-rank control.
- `six_axis_cpu_report.json`: machine-readable benchmark output.

## Reproduction

From this directory:

```bash
python -m unittest -v test_six_axis_braid.py
python benchmark_six_axis_braid.py --shape 8,8,6,6,4,4 --rank 3 --batch 8 --iterations 80 --output six_axis_cpu_report.json
python -m py_compile six_axis_braid.py test_six_axis_braid.py benchmark_six_axis_braid.py
```

The recorded timing run used `OPENBLAS_NUM_THREADS=1` to reduce thread-scheduling noise.

## Next engineering gates

1. Add adaptive rank selection and a sparse INT4 residual, comparing both weight error and calibration-output error.
2. Test uneven ranks across the six axes; do not assume symmetric dimensions.
3. Fit actual Hugging Face expert matrices reshaped into six axes and compare output error on captured activation vectors.
4. Test a hybrid CP + Tucker core for interactions that CP rank cannot efficiently represent.
5. Implement a batched CPU kernel and compare against optimized BLAS at realistic expert dimensions.
6. Only then implement a fused CUDA contraction, preserving the NumPy/PyTorch reference as the correctness oracle.

**Scope:** synthetic CPU research prototype only. No pretrained weights, CUDA device, physical clockless hardware or end-to-end model were tested.
