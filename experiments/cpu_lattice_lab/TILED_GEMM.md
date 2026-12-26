# MatrixFlow tiled INT4 GEMM experiment

## Purpose
Move beyond a single dot product to a dense neural-network primitive:
\(C_{M\\times N}=A_{M\\times K}B_{K\\times N}\), with signed two's-complement INT4 operands.

## Layout and implementation
- A is packed row-major; B is stored as packed columns so each output dot product reads contiguous operand streams.
- Output loops are blocked in 4x4 output tiles.
- The scalar implementation is the correctness reference.
- The AVX2 implementation unpacks signed nibbles in vector registers, widens to INT16, multiplies, pairwise accumulates, and finishes any K tail scalarly.
- Every AVX2 output is compared against the scalar result before timing is accepted.
- The GitHub Actions matrix compiles and runs both generic and AVX2 builds on separate hosted CPU jobs.

## What this does and does not establish
This is a correctness-first packed INT4 GEMM microbenchmark. It is not yet a transformer layer or a complete MatrixFlow NPU. The current implementation uses output tiling but computes each output dot product independently; it does not yet reuse decoded A/B tiles across multiple outputs. That is the next optimization target.

## CI workloads
The workflow runs square matrices at 64, 128, and 256 with K divisible by 32, five repetitions, and uploads separate portable/AVX2 output artifacts. Record the runner CPU model from the job log when comparing timings.

## Next engineering steps
1. Verify this CI run and archive actual measurements.
2. Implement register-level reuse of an A row across multiple B columns (and vice versa) within each output tile.
3. Compare packed decode-on-the-fly against pre-unpacked INT8/INT16 paths.
4. Add a reference FP4 E2M1 conversion path separately; do not conflate signed INT4 with floating-point FP4.
5. Integrate the kernel into a real projection workload and report end-to-end latency and memory traffic.
