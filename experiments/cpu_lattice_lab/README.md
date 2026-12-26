# MatrixFlow CPU Lattice Lab

This experiment establishes a low-level CPU baseline for packed signed INT4
lattice arithmetic. It separates correctness from speed claims.

## Implemented
- Two signed 4-bit values per byte (two's-complement nibble encoding).
- Scalar packed-dot-product reference.
- Optional AVX2 path: unpack 32 signed nibbles per loop, widen to 16-bit
  lanes, multiply, pairwise accumulate into 32-bit lanes, reduce to 64-bit.
- Exact output comparison before speedup is reported.
- GitHub Actions matrix with two independent CPU jobs: portable and AVX2.

## Run locally
Portable:
```bash
g++ -O3 -std=c++17 -Wall -Wextra -Wpedantic experiments/cpu_lattice_lab/packed_int4_dot.cpp -o packed_int4_dot
./packed_int4_dot 1048576 11
```
AVX2 on a compatible x86 CPU:
```bash
g++ -O3 -mavx2 -DMF_AVX2 -std=c++17 experiments/cpu_lattice_lab/packed_int4_dot.cpp -o packed_int4_dot
./packed_int4_dot 1048576 11
```

## Interpretation and limitations
This is one primitive, not end-to-end neural-network inference. It does not yet
include FP4 E2M1, matrix tiling, activation fusion, attention, cache-blocked GEMM,
expert routing, or model-quality evaluation. The speedup compares AVX2 packed
arithmetic against scalar packed arithmetic on the same runner. Retain lscpu
output with each result because hosted CPU models and load can vary.

Next experiments: SIMD unpack + dot; pre-unpacked SIMD dot; tiled packed GEMM;
fused dequantise/multiply/accumulate; expert-axis shared-basis reconstruction
including reconstruction cost. A compact representation is only an acceleration
if the complete load/decode/compute/store path is faster or reduces data traffic.

## CI execution
The workflow is installed on the default branch and runs two independent
GitHub-hosted Ubuntu CPU jobs in parallel. Each job records CPU details, checks
exact arithmetic, measures median latency, and uploads a text artifact.
Benchmark numbers are only accepted after the correctness check passes.