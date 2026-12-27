# MatrixFlow CPU Lattice Lab — Results

## First hosted-runner result

Run: GitHub Actions run `51990902519` (PR validation run). Both jobs completed successfully.

| Runner job | CPU exposed to runner | Build | Median time for 1,048,576 signed-INT4 products |
|---|---|---|---:|
| Portable | AMD EPYC 9V74, 4 vCPU, AVX2 available | Generic scalar build | 4.48834 ms |
| AVX2 | AMD EPYC 9V45, 4 vCPU, AVX2 available | Scalar and AVX2 builds | 4.37086 ms scalar; 0.158546 ms AVX2 |

The AVX2 runner measured **27.57×** lower latency than its own scalar packed-INT4 reference for this dot-product microbenchmark. Both paths returned the exact same signed 64-bit result (`255214`); the job printed `correctness=PASS`.

## Interpretation

- The comparison supporting the 27.57× figure is within one runner: scalar and AVX2 were measured on the same AMD EPYC 9V45 virtual CPU allocation.
- The portable and AVX2 jobs ran on separate hosted machines in different Azure regions. Their absolute timings should not be compared as a controlled CPU-model benchmark.
- The portable job was compiled without AVX2 intrinsics; its host did expose AVX2. It is a generic-build baseline, not a non-AVX2 hardware test.
- This is a packed signed-INT4 dot-product primitive, not FP4 E2M1, matrix multiplication, transformer inference, or a full MatrixFlow lattice speedup.
- The first AVX2 compile emitted a misleading-indentation warning. The source was cleaned up afterward; the updated source and three-size benchmark are awaiting the next CI validation.

## Next experiments

1. Re-run at 65,536, 1,048,576 and 16,777,216 values to expose cache/working-set effects.
2. Compare packed decode+dot against pre-unpacked SIMD dot to isolate decode overhead.
3. Build cache-blocked INT4 GEMM with fused unpack, multiply and accumulation.
4. Add shared-basis lattice reconstruction and account for its complete cost.
5. Only then integrate a transformer projection or MoE expert workload.

All timing values are microbenchmark observations, not general performance guarantees.

## Four-runner two-hour endurance validation

Run: GitHub Actions run `51991716094`, commit `b2923853c8620901fd2b08585120757e2e09baa1`. All four jobs completed with **success**. Each soak log independently records `elapsed_seconds=7200`.

| Runner job | Completed soak cycles | Correctness PASS records | Correctness failures |
|---|---:|---:|---:|
| Ubuntu 22.04 portable | 10,492 | 62,952 | 0 |
| Ubuntu 22.04 AVX2 | 9,486 | 56,916 | 0 |
| Ubuntu 24.04 portable | 10,783 | 64,698 | 0 |
| Ubuntu 24.04 AVX2 | 8,689 | 52,134 | 0 |

The PASS counts cover the packed-dot and tiled-GEMM checks repeated during the soak. Each runner also compiled both benchmark programs and completed the initial three-size dot and GEMM checks. Portable jobs intentionally built only the generic scalar path. AVX2 jobs built and compared scalar and AVX2 paths.

### AVX2 versus scalar, measured on the same runner

Mean of the per-cycle median timings from the two AVX2 jobs:

| Workload | Ubuntu 22.04 scalar | Ubuntu 22.04 AVX2 | Speedup | Ubuntu 24.04 scalar | Ubuntu 24.04 AVX2 | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| INT4 dot, 65,536 values | 0.2942 ms | 0.0138 ms | 21.32× | 0.3163 ms | 0.0143 ms | 22.12× |
| INT4 dot, 1,048,576 values | 4.9400 ms | 0.2203 ms | 22.42× | 5.1770 ms | 0.2294 ms | 22.57× |
| INT4 dot, 16,777,216 values | 78.6916 ms | 3.5623 ms | 22.09× | 82.6111 ms | 3.6944 ms | 22.36× |
| GEMM 64³ | 0.4140 ms | 0.0597 ms | 6.93× | 0.4358 ms | 0.0605 ms | 7.20× |
| GEMM 128³ | 3.2996 ms | 0.4713 ms | 7.00× | 4.9815 ms | 0.4760 ms | 10.47× |
| GEMM 256³ | 39.0505 ms | 3.6494 ms | 10.70× | 46.8686 ms | 3.7115 ms | 12.63× |

These are within-runner scalar-versus-AVX2 ratios. Do not interpret differences between Ubuntu 22.04 and 24.04 as an OS effect: hosted runner CPU allocations can differ. The AVX2 GEMM path remains a straightforward independent dot-product implementation; it does not yet reuse decoded A/B tiles across output cells.

### Engineering conclusions

- The packed signed-INT4 primitive maintained exact agreement with its scalar reference over two-hour soak periods on both OS images and both build variants.
- AVX2 delivered about 21–23× for the packed dot-product microbenchmark on these hosted CPU allocations.
- Tiled GEMM speedup increased with matrix size in these measurements, reaching 10.70× and 12.63× at 256³. This indicates a useful optimization target, not a claim about end-to-end neural inference.
- The next high-value optimization is to decode and stage packed A/B tiles once, then reuse them across multiple output accumulators. Benchmark several tile shapes and include packing, decode, and memory traffic in the accounting.
- These tests use signed two's-complement INT4. They do not validate FP4 E2M1, lossy or lossless lattice reconstruction, transformer accuracy, or model-level token throughput.

Artifacts for all four runner jobs are attached to run `51991716094` and retained by GitHub according to the run's artifact expiry.
