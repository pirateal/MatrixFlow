# MatrixFlow TCG / FP4 Adapter Benchmark Results — 2026-12-28

## Status

**Benchmark workflow PASS; all checksums match. The current bit-sliced prototype is substantially slower end-to-end than scalar C on this runner.** This is a useful negative result: correctness is established for the tested subset, but this implementation does not demonstrate acceleration.

- Workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52285263752
- Artifact: https://github.com/pirateal/MatrixFlow/actions/runs/52285263752/artifacts/18044224160
- Benchmark source: `matrixflow_tcg_fp4_benchmark.c`
- Compiler: `cc -O3 -march=native -std=c11 -Wall -Wextra -Werror`
- Host: GitHub-hosted Microsoft VM, Intel Xeon 6975P-C, 4 visible logical CPUs
- Reported cache: L1D 96 KiB (2 instances), L2 4 MiB (2 instances), L3 480 MiB
- ISA flags include AVX2 and AVX-512; this prototype uses scalar C bitwise operations, not explicit SIMD intrinsics.

The VM-visible processor/cache report is not evidence of exclusive physical host resources.

## Method

The benchmark compares the same 14-operation mix over independent 64-bit values:

MOV, MOVI, AND, OR, XOR, ADD, SUB, SHL, SHR, SAR, EQ, NE, ULT, SLT.

- Scalar path: native scalar C operation for every lane.
- FP4 path: pack 64 independent guest values into 64 bit planes, evaluate each operation through the LUT2-derived bit-sliced implementation, then unpack all 64 results.
- Each profile checksums all outputs and compares scalar and FP4 checksums.
- Packing is measured separately.
- The isolated execution measurement folds all 64 output planes into a checksum to prevent dead-code elimination.
- The end-to-end FP4 time is packing plus evaluation and unpacking. The reported FP4 end-to-end throughput includes packing.
- The scalar and FP4 code paths are compiled with the same compiler and flags.

This is a compact microbenchmark, not a QEMU workload benchmark. It does not include guest decode, TCG translation, memory operations, cache-miss counters, or multicore scaling. Timings are one-run observations on a shared VM and should be repeated before treating small differences as stable.

## Results

| Profile | Values processed | FP4 pack (s) | FP4 execute-only (s) | FP4 execute + unpack (s) | FP4 total (s) | FP4 total (M values/s) | Scalar (M values/s) | Scalar / FP4 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 tile × 2,000 reps | 1,792,000 | 0.010112 | 0.000571 | 0.078586 | 0.088698 | 20.20 | 769.45 | 38.1× |
| 16 tiles × 500 reps | 7,168,000 | 0.200129 | 0.002329 | 0.312945 | 0.513074 | 13.97 | 772.93 | 55.3× |
| 128 tiles × 100 reps | 11,468,800 | 0.330106 | 0.003801 | 0.500443 | 0.830549 | 13.81 | 768.86 | 55.7× |

All three profiles produced identical scalar and FP4 checksums. The independent 1,000-batch correctness suite also passed all 16 LUT2 truth tables and 896,000 lane-level operation cases.

## Interpretation

1. **The bit-sliced inner arithmetic is not the end-to-end cost.** Packing and unpacking 64 independent 64-bit values costs more than simply applying scalar C operators on this CPU.
2. **The 64-lane representation does not automatically provide 64× acceleration.** It trades scalar work for plane transforms, ripple-carry dependencies, and per-bit data movement.
3. **The current kernel is not yet SIMD-optimized.** The next experiment should map bit-plane operations to explicit vector instructions and measure cache traffic and cycles, while keeping the scalar baseline.
4. **Avoid integrating this implementation into QEMU as an acceleration backend yet.** The semantic adapter remains useful as a correctness/reference experiment, but performance must improve first.

## Next engineering experiment

Keep the same 64-lane semantics and benchmark, but reduce representation overhead:

- Keep input values in bit-sliced form across multiple operations rather than pack/unpack for every operation.
- Compare one-operation batches with multi-operation basic blocks; the latter can amortize conversion costs.
- Add explicit AVX2/AVX-512 kernels for LUT2 plane operations, with a portable scalar fallback.
- Benchmark separate hot working sets and streaming sets, and record hardware counters where available.
- Report both kernel-only and end-to-end throughput. Never present kernel-only results as application speedup.

The goal is to discover whether MatrixFlow's FP4 circuit layout is useful when it remains resident in CPU registers/cache and is reused across a meaningful sequence of guest operations.
