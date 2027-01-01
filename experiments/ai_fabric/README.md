# MatrixFlow AI Fabric: first systolic-array experiment

## Purpose

Reproduce selected FPGA/LLM accelerator computational patterns as CPU-executable MatrixFlow experiments, then measure them on independent GitHub-hosted Ubuntu x86-64 and ARM64 runners. This is not an FPGA bitstream, GPU emulator, or claim of hardware-equivalent parallelism. It is a controlled software model of processing-element (PE) organization, local accumulation, tiling, data reuse, and cache locality.

## Research basis

- FPGA Transformer GEMM work demonstrates persistent operand storage, two-level tiling and systolic-like unrolled compute. Its reported standalone GEMM speedups are against an ARM CPU/PyTorch baseline; end-to-end gains are smaller. https://arxiv.org/abs/2503.16731
- AMD FINN explores quantized neural-network inference by generating custom dataflow architectures and streaming layer components. https://github.com/Xilinx/FINN
- Vitis AI's DPU is a micro-coded processor with an ISA and compiled model format, not simply a systolic array. This is a useful reminder that scheduling/control and the compiler matter as much as PE topology. https://xilinx.github.io/Vitis-AI/3.5/html/docs/workflow-system-integration.html
- 2025 coarse-grained PE research describes a 4x4 matrix multiply per PE and reports lower routing/register overhead than scalar PEs on its FPGA implementation. https://ieeexplore.ieee.org/abstract/document/11235351/

## First experiment

The C benchmark compares four exact int8 x int8 -> int32 matrix engines:

1. scalar_ikj: conventional CPU baseline with contiguous B-row access.
2. cache_blocked_32: 32x32 blocking to improve reuse.
3. big_pe_4x4: a coarse-grained 4x4 output tile with local accumulators.
4. systolic_tile_8x8: an 8x8 PE tile that advances the K dimension while retaining each PE's accumulator and streaming A/B lanes.

Sizes: 64, 128, 256 and 512. Every output is checked against the scalar reference using an exact 64-bit checksum before timing is accepted. The working-set estimate includes A, B and C. Three repetitions are reported as median latency and GFLOP/s.

## Interpretation limits

These C kernels model dataflow and PE-local state, but a CPU executes them on ordinary CPU cores and SIMD/cache hierarchy. They do not run concurrently as physical FPGA PEs and do not establish FPGA clock-cycle performance. The first result is a baseline for architecture experiments, not a promise of acceleration. Compiler vectorization, CPU microarchitecture, cache capacity, and tile overhead can change the winner. Keep correctness and cache-miss measurements separate from throughput claims.

## Next experiments

- Add explicit FP4/INT4 packed arithmetic and dequantization, preserving the exact int8 baseline.
- Sweep PE tile dimensions and K-block sizes using detected cache sizes.
- Add hardware performance counters where runner permissions allow; retain portable timing fallback.
- Extend from GEMM to QKV/FFN linear layers, then attention and KV-cache workloads.
- Only after operator-level evidence, integrate a supported operator into a CPU LLM runtime with fallback for other operations.
