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