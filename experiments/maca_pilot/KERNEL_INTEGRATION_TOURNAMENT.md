# MatrixFlow Kernel Integration Tournament

## Objective

Establish exact, measured CPU implementations for MatrixFlow INT8, packed signed
FP4, and multidimensional FP4 matrix multiplication. The tournament separates
storage density, numerical correctness, and execution speed; one is not evidence
of the others.

## Current implementations

In `experiments/maca_pilot/native_matmul.cpp`:

- `mf_matmul_i8_i32`: INT8 operands with INT32 accumulation.
- `mf_matmul_i4_packed_i32`: row-major signed FP4, two's-complement nibbles,
  decoded into bounded tile scratch buffers.
- `mf_matmul_i4_lattice4d_i32`: blocked 4D physical layout with bounded scratch.
- `mf_matmul_i4_packed_avx2_i32`: runtime-dispatched fused AVX2 prototype.
  It decodes packed row-major nibbles directly into vector lanes, accumulates
  bounded K chunks in INT16, then widens to INT32. It avoids full decoded tile
  scratch buffers on supported x86 GCC/Clang hosts and falls back to the
  existing packed kernel elsewhere.

The 4D layout is a distinct physical ordering of the same logical matrix values.
It is not additional mathematical information or compression beyond the exact
nibble representation.

## Stage 1: baseline smoke test

GitHub Actions compiles the C++ source on Ubuntu 24.04, records runner details,
and checks exact results against NumPy INT32 GEMM for square 128x128 and 256x256
matrices at tiles 16, 32, and 64. Seven timing samples are taken after warmup.

Run 52276938739 passed all original INT8, row-FP4, and 4D-FP4 exactness checks.
The original scalar FP4 kernels were slower than INT8 despite using half the
input bytes. See the workflow artifact for full measurements.

## Stage 2: fused AVX2 prototype

Run 52278147795 passed exactness for all six shape/tile combinations.

The fused AVX2 kernel improved on row-packed scalar FP4 in all six cases. It
beat the existing INT8 kernel at tile 16 for both tested sizes, but did not
establish a general INT8 speed advantage at tiles 32 and 64. The 4D layout
showed no consistent advantage over row-packed FP4.

Detailed timings and interpretation:
`experiments/maca_pilot/AVX2_FUSED_FP4_RESULTS.md`.

## Interpretation rules

- Correctness is mandatory; timings with incorrect output are invalid.
- Compare identical shapes, tile sizes, compiler flags, and runner environment.
- Packed input payload is not total memory traffic; include scratch, output,
  conversion, and cache effects when evaluating end-to-end performance.
- Hosted runner CPU models and instruction sets vary. Record actual capabilities.
- A single runner is exploratory evidence, not a cross-machine performance claim.
- Do not replace the portable implementation as the default based on one run.

## Next stages

1. Repeat a compact tile-16/tile-32 comparison on another runner CPU class.
2. Inspect compiler assembly and available hardware counters to verify the
   intended AVX2 path and locate remaining bottlenecks.
3. Prototype reuse of packed B vectors across multiple output rows.
4. Compare row-packed and multidimensional layouts under equivalent work.
5. Add ARM and CUDA backends as separate capability-verified paths.
6. Integrate only validated kernels into the higher-level MatrixFlow tensor and
   lattice execution path.

All development remains on `matrixflow-kernel-integration`; nothing is merged
into `main`.
