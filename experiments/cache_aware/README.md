# MatrixFlow cache-aware CPU experiments

This experiment suite uses the GitHub-hosted Linux runner as a bounded CPU laboratory.

## Questions being tested

1. Does cache blocking improve integer matrix multiplication while preserving exact results?
2. Which tile sizes work best for the runner's observed cache hierarchy?
3. What is the cost of reading FP4 values from packed nibbles versus an unpacked signed-byte reference?
4. Does the packed FP4 path reduce the matrix storage footprint by approximately 2x?

## Workloads

- INT8 matrix multiplication at 64, 128, and 256 square dimensions.
- Reference i-j-k loop compared with blocked i-k-j traversal using 8, 16, and 32 element tiles.
- Signed FP4 matrix-vector multiply, with two 4-bit values per byte, compared against an unpacked int8 reference.
- Three timing samples for matrix multiplication; five passes for matrix-vector multiply.
- Every optimized result is checked exactly against its reference.

## Interpretation

This is an initial microbenchmark, not a claim that FP4 nibble decoding is faster than native byte arithmetic. The packed path tests storage density and decode overhead. The blocked path tests data reuse. Timings are short and subject to virtualized-runner noise, so compare patterns across repeated runs rather than treating one result as a universal CPU specification.

The runner's CPU/cache topology is recorded on every run because GitHub-hosted runner hardware can vary. The workload is deliberately single-process and bounded to avoid exhausting shared CI resources.

## Next experiments

- Sweep tiles around measured L1/L2 boundaries.
- Add 1/2/4-thread scaling only after single-thread results are stable.
- Add a MatrixFlow lattice traversal with identical mathematical work and explicit bytes-read/bytes-written accounting.
