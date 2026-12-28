# MatrixFlow fused AVX2 FP4 kernel — first runner results

Date: 2026-12-28  
Branch: `matrixflow-kernel-integration`  
Workflow run: https://github.com/pirateal/MatrixFlow/actions/runs/52278147795

## Implementation

Added `mf_matmul_i4_packed_avx2_i32` to `native_matmul.cpp`.

- Runtime dispatch uses AVX2 when the x86 GCC/Clang host supports it.
- The vector kernel reads packed row-major FP4 directly and decodes nibbles into AVX2 lanes.
- It multiplies and accumulates in 16-bit lanes in bounded K chunks of 256, then widens into INT32 output.
- No full decoded A/B tile scratch buffers are created by this path.
- Unsupported architectures and compilers fall back to the existing packed scalar kernel.
- The smoke test checks exact equality against NumPy INT32 GEMM before timing each case.

## Results

Median milliseconds from seven samples per kernel. The four timings in each row are INT8, existing row-packed FP4, existing 4D FP4, and fused AVX2 FP4 respectively.

| Shape | Tile | INT8 | Row FP4 | 4D FP4 | Fused AVX2 FP4 |
|---|---:|---:|---:|---:|---:|
| 128³ | 16 | 0.404 | 0.524 | 0.539 | 0.263 |
| 128³ | 32 | 0.256 | 0.340 | 0.338 | 0.265 |
| 128³ | 64 | 0.224 | 0.279 | 0.273 | 0.265 |
| 256³ | 16 | 3.050 | 4.007 | 4.124 | 2.029 |
| 256³ | 32 | 1.983 | 2.544 | 2.548 | 2.022 |
| 256³ | 64 | 1.782 | 2.134 | 2.116 | 2.022 |

All six fused AVX2 cases passed exact numerical comparison.

## Interpretation

- Fused AVX2 improves on the existing row-packed FP4 implementation in all six cases, by approximately 5–50%.
- It beats the current INT8 baseline at tile 16 for both tested matrix sizes.
- It is approximately level with or slower than INT8 at tiles 32 and 64. Therefore, there is not yet a general FP4 compute-speed win.
- The strongest early result is the 256³, tile-16 case: fused AVX2 FP4 is about 1.50× faster than the current row-FP4 kernel and about 1.50× faster than the measured INT8 baseline.
- The 4D layout still does not show a reliable performance advantage over row-packed FP4.

## Limitations and next experiment

This is a single hosted-runner experiment, not a cross-machine result. Compiler auto-vectorization and runner CPU scheduling affect timings. The INT8 baseline is the existing C++ kernel, not an optimized vendor BLAS implementation. The AVX2 kernel vectorizes 16 output columns and processes K in 256-element accumulation chunks; its current implementation should be treated as a prototype.

Next: keep the workload small and isolate tile-16 versus tile-32 behaviour. Inspect generated assembly and hardware counters where available, then test a second AVX2 strategy that reuses packed B vectors across multiple output rows. Do not replace the existing kernels as the default until repeat runs on different CPU classes confirm the result.
