# Pass 5 — Native CPU Cache Kernel

## Objective

Move from NumPy reference operations to a native C++ kernel and test whether cache-aware tiling and SIMD improve execution. The first target is FP32 matrix multiplication, a controlled baseline primitive used by MatrixFlow's projection and lattice operations.

## Kernel

`cpu_cache_kernel.cpp` implements:

- A row-major reference kernel using i-k-j ordering.
- A cache-blocked i-k-j kernel with configurable square tiles.
- Runtime AVX2 dispatch on GCC/Clang x86, with a portable scalar fallback.
- L2 cache-size discovery from Linux CPU sysfs, with a documented fallback estimate.
- Candidate tiles 16, 32, 64 and an automatically selected tile based on 75% of reported L2 capacity.

The automatic tile estimate budgets three FP32 tiles (A, B, C) against 75% of the reported L2 size. It is only a first heuristic: associativity, competing data, per-core/shared L2 topology, prefetching, and actual cache residency are not yet modeled.

## Measurement discipline

- Compile with `-O3 -std=c++17`; AVX2 is selected at runtime where compiler and CPU support it.
- Initialize matrices deterministically and compute the reference output before timing.
- Compare every blocked output against the reference.
- Report median wall-clock time over repeated runs.
- The CI smoke test is a correctness/operation check, not a meaningful performance claim. Use larger dimensions and repeated local runs for performance analysis.

## Run

```bash
python experiments/computational_architecture/test_cpu_cache_kernel.py
```

Or compile and run manually:

```bash
c++ -O3 -std=c++17 experiments/computational_architecture/cpu_cache_kernel.cpp -o cpu_cache_kernel
./cpu_cache_kernel --n 512 --repeats 9
```

## Next steps

1. Run matrix sizes whose working sets fit in L1, L2, LLC and DRAM; compare tile sweeps.
2. Add an FP4/INT4 packed kernel and compare decode cost against memory-bandwidth savings.
3. Implement a fused shared-latent multi-output projection so latent data remains cache-resident.
4. Add Linux performance-counter measurements (cycles, instructions, cache misses) where runner permissions permit; do not infer cache hit rates from latency alone.

## Limits

This test does not directly pin data in L2 or prove that a given tile remained resident. It shapes reuse to make cache residency likely and discovers the nominal L2 capacity. Hardware counters and controlled machine metadata are needed for stronger claims.
