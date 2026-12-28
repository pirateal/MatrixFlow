# MatrixFlow Kernel Integration Tournament

## Objective

Establish a measured, exact CPU baseline for the existing MatrixFlow native INT8,
row-packed signed FP4, and 4D-lattice signed FP4 matrix multiplication kernels.
This is a staged integration effort, not a claim that packed FP4 is already faster.

## Existing implementation

The tournament reuses \`experiments/maca_pilot/native_matmul.cpp\`:

- \`mf_matmul_i8_i32\`: INT8 operands and INT32 accumulation.
- \`mf_matmul_i4_packed_i32\`: two signed two's-complement FP4 values per byte,
  decoded into bounded tile scratch buffers before accumulation.
- \`mf_matmul_i4_lattice4d_i32\`: blocked 4D layout, with local tiles stored
  contiguously and decoded into bounded scratch buffers.

The 4D layout is a distinct physical ordering of the same logical matrix values.
It must not be described as additional mathematical information or lossless
compression beyond the exact nibble representation.

## Stage 1: runner smoke test

The GitHub Actions workflow compiles the existing C++ source on Ubuntu 24.04,
records guest-visible CPU details, then checks exact output against NumPy INT32
matrix multiplication for square 128x128 and 256x256 matrices at tile sizes
16, 32, and 64. It records seven timing samples after warmup.

The workflow is intentionally small. It does not run large sweeps or modify
\`main\`. The report records exactness, median/min/max timings, packed input
bytes, and relative timing comparisons.

## Interpretation rules

- Correctness is mandatory; a timing result with an incorrect output is invalid.
- Compare the same shapes, tile sizes, compiler flags, and runner environment.
- A smaller packed input payload does not prove lower total memory traffic.
- Current FP4 kernels perform scalar nibble decoding into scratch tiles; they are
  not yet SIMD-specialized and may be slower than the INT8 baseline.
- Hosted runner CPU models and available instruction sets vary. Record actual
  capabilities rather than assuming AVX2 or AVX-512.
- These first results are exploratory single-runner measurements, not a
  cross-machine performance claim.

## Next stages

1. Inspect Stage 1 correctness and timing results.
2. Add explicit runtime CPU feature detection and a portable baseline.
3. Prototype AVX2 nibble unpack and fused multiply-accumulate kernels only if
   the baseline identifies a worthwhile bottleneck.
4. Compare row-major and multidimensional layouts with equivalent work and
   exactness requirements.
5. Add ARM and CUDA backends as separate, capability-verified paths.
6. Integrate the best validated kernels into MatrixFlow's higher-level
   tensor/lattice execution path.

All development remains on \`matrixflow-kernel-integration\` until explicitly
approved for integration elsewhere.
