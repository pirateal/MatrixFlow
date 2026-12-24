# Pass 5 — Native CPU Cache Kernel

## Objective

Move from NumPy reference operations to native C++ and test whether cache-aware tiling and SIMD improve execution. FP32 matrix multiplication is the controlled baseline primitive.

## Kernel variants

`cpu_cache_kernel.cpp` now reports three distinct paths:

1. **Reference:** row-major i-k-j loop, scalar source implementation.
2. **Blocked scalar:** same i-k-j inner operation, with i/k/j tiles. This isolates the effect of loop blocking more cleanly.
3. **Blocked AVX2:** the same blocked traversal, with eight FP32 values processed per AVX2 vector where supported.

Runtime AVX2 dispatch is used on GCC/Clang x86. On unsupported compiler/CPU combinations the AVX2-labelled wrapper falls back to scalar; inspect the JSON `avx2` field before interpreting that row as SIMD.

The program reads nominal L2 capacity from Linux CPU sysfs when available; otherwise it reports a 256 KiB estimate. Candidate tiles are 16, 32, 64 and an automatic heuristic. The heuristic budgets three FP32 tiles against 75% of nominal L2, but is not a cache-residency guarantee.

## Measurement discipline

- Compile with `-O3 -std=c++17`.
- Deterministic input matrices and full-output numerical comparison.
- One untimed warm-up per kernel/shape/tile.
- Median of repeated wall-clock samples.
- Report scalar blocked and AVX2 blocked timings separately:
  - `tiling_speedup`: reference / blocked scalar.
  - `tiling_plus_simd_speedup`: reference / blocked AVX2.
- CI smoke is a compile/correctness/accounting check, not a meaningful performance claim. Small matrices are especially sensitive to timer noise and cache warmth.

This still is not a fully controlled microarchitecture benchmark: the compiler may auto-vectorise the reference loop, CPU frequency and scheduling vary, and the three variants are not pinned to a core. Use repeated larger runs and hardware counters before drawing conclusions.

## Run

```bash
python experiments/computational_architecture/test_cpu_cache_kernel.py
```

For a larger manual run:

```bash
c++ -O3 -std=c++17 experiments/computational_architecture/cpu_cache_kernel.cpp -o cpu_cache_kernel
./cpu_cache_kernel --n 512 --repeats 11
./cpu_cache_kernel --n 1024 --repeats 11
```

## Next steps

1. Sweep sizes across cache and memory regimes (e.g. N=64, 128, 256, 512, 1024).
2. Add packed INT4/FP4 arithmetic with an explicit encoding and exact reference semantics.
3. Implement a fused shared-latent multi-output projection to test whether MatrixFlow can reuse intermediate values while they remain cache-resident.
4. Collect cycles, instructions and cache misses with `perf stat` where permissions allow; record permission failures rather than inferring cache hit rates from elapsed time.

## Limits

The code does not lock data into L2 or directly measure cache hits. Nominal L2 size is only a heuristic input. The current kernel is a controlled research baseline, not a production GEMM implementation and not evidence of a speedup on the user's PC.
