# MatrixFlow bit-sliced cache fabric benchmark

This stage reuses the established MatrixFlow packed-FP4 SIMD/bit-lane implementation rather than the naive lookup-table circuit prototype.

## Operators

- Packed base-16 two-digit addition with low-nibble carry into the high nibble.
- Independent FP4 lane addition with separate carry flags.

## Backends

Runtime-detected scalar, AVX2, AVX-512 (when exposed and OS-enabled), and ARM NEON/SVE (where available). All exposed backends are tested against the scalar reference.

## Test method

The workflow records guest-visible CPU/cache metadata, compiles with conservative baseline flags, runs exhaustive correctness tests, and benchmarks seven working-set sizes from 4 KiB through 16 MiB. It runs short 4 MiB output workloads with three repetitions. Optional Linux perf counters are collected when permitted by the hosted runner.

The benchmark's logical output throughput is not DRAM bandwidth and does not prove physical cache residency. Compare the per-array working set with reported cache sizes, then repeat with competing cache pressure before making residency claims.

## Hypothesis

Bit-sliced SIMD should outperform the naive per-element LUT prototype by processing many packed FP4 values per vector instruction. It remains CPU-executed SIMD, not autonomous clockless logic. CPU-cycle and instruction counters are needed to quantify how much conventional execution remains.

## Follow-on

If this primitive benchmark wins and validates, add fused multi-stage circuits to avoid writing intermediate arrays: video colour transform, audio FIR/mixer, then a streaming pipeline with frame/sample latency and CPU-time accounting.
