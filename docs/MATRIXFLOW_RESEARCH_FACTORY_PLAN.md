# MatrixFlow Research Factory — Engineering Plan

## Objective
A repeatable CPU-first experimental platform to discover useful multidimensional layouts, reversible encodings, distributed representations and matrix logic operations. GitHub Actions workers are independent research jobs, not autonomous AI agents. Each has a bounded task, deterministic inputs, executable acceptance tests and an artifact report.

## Worker teams
1. Lattice engineering: dimensions, FP4 packing, coordinate transforms, layout cost and reconstruction.
2. Distributed/holographic-inspired storage: spread information across planes; test retrieval, erasures, corruption and exact reconstruction against ordinary erasure codes.
3. DNA-inspired encoding: four-symbol mapping, sequence constraints, indexing and error correction. Separate alphabet efficiency from physical storage cost.
4. Computational logic: FP4 gates, adders, routing, multi-plane operations, nonlinear transforms and feedback networks.
5. Controller integration: address mapping, block lifecycle, checksums, persistence and matrix/tape interface.
6. Analysis: aggregate JSON artifacts, compare payload versus overhead, correctness, runtime and memory; identify next experiments.

## Research protocol
- Every experiment records deterministic input seeds, size, dimensions, representation, elapsed time and correctness.
- Compression or amplification claims include all metadata, parity and reconstruction data.
- Exact reconstruction and approximate retrieval are separate metrics.
- Compare with bytes, NumPy arrays, ordinary files and standard parity before claiming an advantage.
- Preserve failed and negative results.
- CPU validation comes first; CUDA, FPGA and physical optical prototypes are separate stages.

## Initial acceptance criteria
- 64³ FP4 cube packs two 4-bit cells per byte and round-trips exactly.
- Distributed 3+1 XOR representation reconstructs any one missing shard and reports 4/3 storage overhead.
- Four-symbol DNA-inspired mapping round-trips every byte exactly and reports four symbols per byte.
- FP4 AND/OR/XOR and 4-bit addition are exhaustively checked for all 256 input pairs.
- MatrixLTO controller integration passes sequential write/read.
- Workers upload JSON and the aggregator emits one summary.

## Next research sweep
- Test 8³, 16³, 32³, 64³ and 128³ lattices and FP4/FP8 widths.
- Compare row-major, tiled, Morton/Z-order and plane-interleaved addressing.
- Test multi-dimensional parity, Reed-Solomon and local reconstruction.
- Test associative retrieval using sparse/dense patterns; report false matches and exact recall.
- Explore tensor factorization and nonlinear cross-lattice transforms, measuring reconstruction error and compute cost.
- Benchmark sequential/random reads and writes, CPU cache effects and memory traffic.
- Keep software models distinct from claims about physical holographic storage or FPGA hardware.
