# MatrixFlow Accelerator Path — From Software GPU to Hardware

**Status:** Engineering proposal; no physical GPU is claimed or implemented by this document.

## The realistic opportunity

MatrixFlow cannot create a physical GPU merely by running software on a GitHub CPU runner. It can, however, implement a GPU-like compute architecture: a command processor, tiled matrix engines, memory layouts, execution queues and a portable kernel interface. The first backend can run on CPU. A CUDA backend can use a real NVIDIA GPU when one is available; an FPGA/RTL backend is a separate hardware-development path.

## Proposed architecture

- **Host/controller:** schedules MatrixFlow operations and owns buffers.
- **Tile engine:** executes fixed-size matrix/lattice tiles, initially 16x16 or 32x32.
- **Data formats:** FP4/INT4 packed values, INT8 accumulation and FP32 reference checks.
- **Operation graph:** matrix multiply, XOR/bit-plane operations, tensor contraction and reconstruction.
- **CPU reference backend:** deterministic implementation used to verify correctness on every runner.
- **CUDA backend:** optional implementation selected only when CUDA runtime and a real device are detected.
- **Hardware interface:** keep tile descriptors and operation semantics independent of the backend so a future FPGA/RTL prototype can implement the same contract.

## Validation sequence

1. Define a small command format and tile descriptor.
2. Implement CPU reference kernels and numerical correctness tests.
3. Measure data movement, packing/unpacking overhead and operations per second.
4. Add an optional CUDA backend and require an actual device check before running it.
5. Compare CPU and CUDA results against the same reference vectors.
6. Only then explore FPGA/RTL or a custom accelerator board.

## First benchmark

Use a reproducible matrix workload:
- dimensions: 256x256, 1024x1024 and 4096x4096 where memory permits
- input: FP4/INT4 packed values
- accumulation: INT32 or FP32 reference
- report: correctness, wall time, throughput, peak memory and bytes moved
- backends: CPU reference first; CUDA only when a supported GPU is visible

A CPU-only success must be labelled CPU. Do not describe software emulation or llvmpipe graphics as a physical GPU.
