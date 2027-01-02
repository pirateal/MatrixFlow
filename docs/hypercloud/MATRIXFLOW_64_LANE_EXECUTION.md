# MatrixFlow independent 64-lane execution experiment

Status: qualification pending on Ubuntu x86-64 and ARM64.

## Question

Can the existing bit-sliced FP4 adapter execute one arithmetic dataflow over 64 independent 64-bit values, and does it outperform a scalar loop on ordinary CPU hardware?

## Method

The harness initializes 64 distinct deterministic values, keeps them as 64 bit-sliced lanes, repeatedly applies a three-stage xorshift dataflow, unpacks all 64 outputs, and compares every lane against an independent scalar C reference. The benchmark records scalar and bit-sliced elapsed time on each runner.

This is a single-threaded CPU experiment. The 64 lanes are independent data elements, not OS threads, vCPUs, or 64 physical cores. The test measures the software FP4/LUT adapter, not native FPGA hardware.

## Interpretation

A correctness pass proves independent lane semantics for this operation sequence. Timing is a microbenchmark only: it does not include QEMU state transfer, instruction decoding, translator dispatch, or a full guest workload. A speed ratio below 1 means the bit-sliced path is slower. Even if slower, the result can identify operation patterns and batch sizes worth optimizing.

## Reproducibility

Workflow: [MatrixFlow independent 64-lane CPU qualification](../.github/workflows/matrixflow-64-lane-benchmark.yml).

The workflow runs the same strict C11 test on x86-64 and ARM64 and uploads timing output. No GPU/CUDA is used.

## Initial measured result (2027-01-02)

Workflow: [run 53270971262](https://github.com/pirateal/MatrixFlow/actions/runs/53270971262). Both jobs passed, with identical output hash `52e1f65c51e40bb8` after 20,000 rounds over 64 independent inputs.

| Host | Scalar loop | Generic bit-sliced FP4 | Scalar / bit-sliced |
|---|---:|---:|---:|
| Ubuntu x86-64 | 0.292 ms | 5.018 ms | 0.0583× |
| Ubuntu ARM64 | 0.702 ms | 2.958 ms | 0.2373× |

The generic bit-sliced path was approximately 17.1× slower on x86-64 and 4.2× slower on ARM64 in this microbenchmark. This is a useful negative result: correctness and 64-lane semantics are established, but this implementation is not yet an acceleration technique for this workload.

Likely cost centres to investigate next are the generic per-op zeroing, repeated full-width bit-plane passes, scalar packing/unpacking, and the host compiler's ability to vectorize the scalar reference. The next experiment should compare a fused bit-plane dataflow, compiler-vectorized scalar/SIMD baselines, and larger independent batches. Do not promote the FP4 adapter as an accelerator until end-to-end results beat those baselines.
