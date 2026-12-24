# Pass 5 — CPU Cache Sweep Results

## Environment

- Execution: GitHub-hosted Ubuntu CPU runner (not the user's local PC).
- Compiler: GCC via `c++ -O3 -std=c++17`.
- Runtime detected AVX2 support.
- Linux sysfs reported nominal L2 capacity: 1,048,576 bytes (1 MiB).
- Deterministic FP32 matrices; one warm-up and five timed samples per variant; median reported.
- Workflow run: https://github.com/pirateal/MatrixFlow/actions/runs/51547743480

## Best scalar-blocked tile per tested shape

| N | Best scalar tile | Reference (ms) | Scalar blocked (ms) | Scalar speedup | AVX2 blocked same tile (ms) | AVX2 / reference |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 128 | 0.1823 | 0.1746 | 1.044× | 0.2362 | 0.772× |
| 256 | 128 | 1.5792 | 1.4160 | 1.115× | 1.8701 | 0.844× |
| 384 | 128 | 5.2060 | 4.7945 | 1.086× | 6.6516 | 0.783× |

All scalar-blocked and AVX2 outputs matched the reference exactly in these tests (maximum absolute error 0.0 for the tested deterministic inputs).

## Interpretation

1. Cache blocking produced a small improvement at the best tile: approximately 4–12% across these shapes.
2. The explicit AVX2 blocked kernel was slower than the reference path in this implementation. The reference loop may already be auto-vectorised by the compiler, and the explicit AVX2 path has additional loop/tile overhead. This result is a reason to inspect compiler output and redesign the kernel, not evidence that AVX2 is intrinsically slower.
3. Tile 128 was best among the tested candidates for all three sizes. This is not a universal optimum; only four tile candidates were tested, and only three matrix sizes.
4. L2 size alone did not predict a large gain. The nominal cache capacity is not a measurement of cache hits or misses.

## What this does and does not prove

**Supported:** the native kernels compile and pass exactness checks; on this runner and workload, scalar blocking at tile 128 gave modest measured improvements; the explicit AVX2 implementation did not win.

**Not established:** energy reduction, cache-miss reduction, a hardware speedup on the user's i5-10400, a universal tile size, or MatrixFlow computational amplification. No hardware performance counters were collected, and the runner's CPU model/frequency and scheduling conditions are not controlled.

## Next engineering experiment

The next meaningful MatrixFlow-specific test is a fused multi-output shared-latent projection. It should compute the shared latent vector once, reuse it across output heads while it remains hot in cache, and compare against independent per-head projections. That tests MatrixFlow's central reuse hypothesis more directly than another generic GEMM tile sweep.
