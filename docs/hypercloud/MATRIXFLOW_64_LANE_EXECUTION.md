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
