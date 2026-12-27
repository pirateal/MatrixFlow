# MatrixFlow Communication Processing Unit (MFCU)

A small, bounded CPU prototype for the communication side of a distributed MatrixFlow system.

## First-stage scope

- Lossless signed INT4 nibble packing/unpacking with exact round-trip validation.
- Scalar reference implementations for bytewise XOR and four-shard XOR parity.
- AVX2 implementations of XOR and parity, with scalar tails for arbitrary lengths.
- Fixed-size throughput benchmark and output checksums.
- Portable build remains available when AVX2 is not compiled.

## Build and run

```bash
g++ -O3 -std=c++17 -Wall -Wextra -pedantic mfcu_comm.cpp -o mfcu_portable
./mfcu_portable

g++ -O3 -std=c++17 -mavx2 -Wall -Wextra -pedantic mfcu_comm.cpp -o mfcu_avx2
./mfcu_avx2
```

Only run the AVX2 binary on a CPU that reports AVX2 support. The CI workflow checks the runner feature flag before compiling/running it.

## What this does not claim

INT4 packing halves representation size relative to one byte per value, but is not itself a compression algorithm. XOR/parity speedups do not increase physical network link speed. This prototype measures CPU-side transform throughput; it does not yet measure sockets, end-to-end network latency, queueing, copies, or a real distributed node exchange.

## Next experiment gates

1. Add framed message batching and a loopback/two-process transport benchmark.
2. Account for payload bytes, headers, copies, CPU time and end-to-end latency.
3. Compare MatrixFlow framing against a plain byte-buffer baseline.
4. Only then investigate multidimensional lattice routing or FPGA implementation.
