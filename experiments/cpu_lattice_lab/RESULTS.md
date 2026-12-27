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


## Decode-once reuse experiment — run 13 preliminary results

Run: GitHub Actions run `52044671498`, commit `17d5078947441a795a75ff92136226bab835aa98`. All four runner jobs compiled the new experiment, completed the 64/128/256 correctness checks, and uploaded decode-once artifacts. The two-hour soak step is still running; these are preliminary benchmark measurements.

### End-to-end packed reference versus unpack-once + decoded GEMM

Times are milliseconds from the uploaded runner artifacts. Decode time is included in the combined decoded path.

| Runner/build | Shape | Packed reference | Unpack once | Decoded scalar GEMM | Decode + scalar GEMM | Decode + AVX2 GEMM |
|---|---:|---:|---:|---:|---:|---:|
| Ubuntu 22.04 portable | 64³ | 0.4593 | 0.0413 | 0.0395 | 0.0807 | not built |
| Ubuntu 22.04 portable | 128³ | 6.5010 | 0.2333 | 0.4806 | 0.7139 | not built |
| Ubuntu 22.04 portable | 256³ | 60.9358 | 0.7659 | 2.4447 | 3.2105 | not built |
| Ubuntu 22.04 AVX2 | 64³ | 0.4499 | 0.0243 | 0.0334 | 0.0577 | 0.0989 |
| Ubuntu 22.04 AVX2 | 128³ | 5.0084 | 0.1387 | 0.2527 | 0.3914 | 0.7375 |
| Ubuntu 22.04 AVX2 | 256³ | 45.7682 | 0.6004 | 1.9939 | 2.5943 | 5.3346 |
| Ubuntu 24.04 portable | 64³ | 0.4576 | 0.0377 | 0.0332 | 0.0709 | not built |
| Ubuntu 24.04 portable | 128³ | 5.4600 | 0.1589 | 0.2473 | 0.4061 | not built |
| Ubuntu 24.04 portable | 256³ | 41.7387 | 0.5882 | 1.7083 | 2.2965 | not built |
| Ubuntu 24.04 AVX2 | 64³ | 0.3957 | 0.0080 | 0.0181 | 0.0261 | 0.0735 |
| Ubuntu 24.04 AVX2 | 128³ | 3.1416 | 0.0560 | 0.1334 | 0.1894 | 0.5807 |
| Ubuntu 24.04 AVX2 | 256³ | 35.7010 | 0.5410 | 1.0293 | 1.5703 | 4.7207 |

### Interpretation and next correction

- Decode-once plus scalar GEMM is substantially faster than the packed reference in these measurements: approximately 5.7–19.0× depending on runner and matrix size. This comparison includes unpack time, but the decoded arrays are reused only within one GEMM operation; this is not yet a persistent multi-layer cache.
- The current decoded AVX2 kernel is slower than the decoded scalar kernel on all three measured shapes. Do **not** use this AVX2 decoded kernel as the preferred implementation.
- Likely kernel issue: it reduces/stores the vector accumulator for every 16-element chunk and performs scalar lane summation repeatedly. Next revision should accumulate pairwise products in a vector register across the full K loop and reduce once per output, then benchmark against compiler-autovectorized scalar.
- The current implementation materializes full decoded A and B arrays. A future tiled design should unpack only the active A/B tile into reusable scratch buffers, then use each decoded value for multiple output accumulators. Account for scratch traffic and conversion cost.
- All 12 matrix checks in this artifact set report `correctness=PASS`. This validates the signed-INT4 arithmetic for these deterministic test shapes, not FP4 E2M1 or MatrixFlow lossless reconstruction.

## Staged INT4 tile reuse + nonlinear 4D FP4 — short-run results

Validated by GitHub Actions runs `52046839272` (#17) and `52046842897` (#18). Both runs completed successfully on all four Ubuntu 22.04/24.04 portable/AVX2 jobs.

### Staged decode/reuse GEMM

The staged kernel decodes A and B into small scratch tiles, then reuses each decoded value across multiple output accumulators. It was compared against the packed scalar reference on the same runner, including decode/staging work.

| Runner/build | 64³ | 128³ | 256³ |
|---|---:|---:|---:|
| Ubuntu 22.04 portable | 8×8, 3.05× | 8×8, 5.18× | 8×8, 5.39× |
| Ubuntu 24.04 portable | 8×8, 4.00× | 8×8, 3.95× | 8×8, 5.35× |
| Ubuntu 22.04 AVX2 host (staged kernel compiled scalar) | 8×8, 3.75× | 8×8, 4.61× | 8×8, 5.31× |
| Ubuntu 24.04 AVX2 host (staged kernel compiled scalar) | 8×8, 4.24× | 8×8, 3.66× | 8×4, 5.70× |

The staged-reuse executable is deliberately compiled without AVX2 flags in this experiment; the AVX2 labels identify the runner/build matrix, not SIMD execution by this new kernel. Every tested tile configuration returned exact agreement with the packed reference. These results indicate decode reuse and multi-output accumulation are promising even before SIMD is added. They do not yet prove an end-to-end neural-network speedup.

### Nonlinear 4D FP4 lattice

All four runner variants exhaustively checked the triangular nonlinear Z16 transform over all 65,536 four-nibble cells: `round_trip=PASS`, `bijective=yes`, checksum `7864320`, validation time approximately 0.033–0.048 ms.

This proves the mapping is exactly reversible over its finite domain. It does **not** show compression, information amplification, fewer operations for a target workload, or a performance gain. The next experiment must use the transform inside a concrete operation and compare total work, memory traffic, and exact output against a conventional representation.

### Next engineering step

1. Keep 8×8 as an initial tile candidate, but test 8×4 and 4×8 around cache and register pressure.
2. Add SIMD to the staged inner multiply/accumulate while preserving tile reuse; compare against compiler-autovectorized scalar.
3. Add a true multi-output accumulator microkernel and report bytes loaded, bytes staged, nibble decodes, and multiply-accumulates.
4. Turn the reversible 4D mapping into a useful lattice operator and benchmark the full encode-operate-decode path. Reject it if it only adds work.

These are separate bounded experiments, not replacements for earlier endurance results. Hosted runner CPU allocations differ, so only within-runner ratios are compared.


## Staged AVX2 multi-output INT4 kernel — run 22

Run: GitHub Actions run `52048194913`, commit `b88a5ec9325ef7277216c37c8d6173b5a5935df6`. All four jobs completed successfully. The portable variants correctly skipped the AVX2-only benchmark. Both AVX2 variants compiled and executed the new multi-output kernel at 64³, 128³ and 256³.

The kernel stages B in reduction-major order, broadcasts one A value, and updates eight int32 output-column accumulators in AVX2 lanes. It checks every measured tile configuration against the exact packed reference.

### Best tested AVX2 staged configuration

| Runner | Shape | M tile | K tile | Staged scalar | Staged AVX2 | AVX2 / scalar | Packed reference / AVX2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ubuntu 22.04 AVX2 | 64³ | 8 | 32 | 0.1731 ms | 0.1341 ms | 1.29× | 4.63× |
| Ubuntu 22.04 AVX2 | 128³ | 8 | 32 | 1.4010 ms | 1.0983 ms | 1.28× | 10.14× |
| Ubuntu 22.04 AVX2 | 256³ | 8 | 32 | 11.1094 ms | 8.6425 ms | 1.29× | 11.76× |
| Ubuntu 24.04 AVX2 | 64³ | 8 | 32 | 0.0863 ms | 0.0758 ms | 1.14× | 3.34× |
| Ubuntu 24.04 AVX2 | 128³ | 8 | 32 | 0.7225 ms | 0.6381 ms | 1.13× | 3.23× |
| Ubuntu 24.04 AVX2 | 256³ | 8 | 32 | 5.7025 ms | 5.5569 ms | 1.03× | 11.58× |

All listed outputs, and all other tested tile configurations, returned `correctness=PASS`. K tile 64 was generally not better than K tile 32. The AVX2 improvement over the staged scalar implementation is modest and runner-dependent; it is not evidence of a universal 1.3× gain. The much larger packed-reference ratios include the benefit of staging/reuse as well as SIMD, so they must not be attributed to AVX2 alone.

### Follow-up corrections

The first run exposed two reporting/maintenance issues:
- The AVX2 benchmark text was printed in job logs but omitted from uploaded artifacts. The workflow artifact list has now been corrected.
- GCC emitted an ignored-attributes warning for a `std::vector<__m256i>` accumulator. The implementation now uses a fixed AVX2 accumulator array to remove that warning.

The warning cleanup and artifact correction are committed after run 22 and require the next workflow run for validation.

### Engineering decision

Keep the multi-output AVX2 path as a measured candidate, not yet the default. The next optimization should reduce staging overhead and improve B/A tile reuse while preserving eight independent output accumulators. Then test irregular dimensions and a representative neural projection. The current benchmark uses square matrices, deterministic synthetic INT4 data, and hosted virtual CPUs; it is not a transformer/MoE benchmark.


## Packed INT4 AVX2 maddubs dot-product experiment — run 26

Run: GitHub Actions run `52049684546`, commit `6ad268ea41add80a0ff5977f0e6a7259d7829c06`. All four jobs completed successfully. The portable jobs built only the scalar path; both AVX2 jobs built and ran the AVX2 path. All outputs matched exactly (`correctness=PASS`).

The AVX2 experiment maps signed INT4 A values into unsigned bytes, uses `VPMADDUBSW` and `VPMADDWD`, and corrects the A offset. The current implementation still performs scalar nibble unpacking into scratch arrays before SIMD arithmetic.

| Runner | Values | Scalar median | AVX2 median | AVX2/scalar |
|---|---:|---:|---:|---:|
| Ubuntu 22.04 AVX2 | 65,536 | 0.356601 ms | 0.566684 ms | 0.63× |
| Ubuntu 22.04 AVX2 | 1,048,576 | 5.73305 ms | 9.20545 ms | 0.62× |
| Ubuntu 22.04 AVX2 | 16,777,216 | 91.6501 ms | 146.933 ms | 0.62× |
| Ubuntu 24.04 AVX2 | 65,536 | 0.253407 ms | 0.480536 ms | 0.53× |
| Ubuntu 24.04 AVX2 | 1,048,576 | 4.15865 ms | 7.90993 ms | 0.53× |
| Ubuntu 24.04 AVX2 | 16,777,216 | 66.7938 ms | 121.55 ms | 0.55× |

### Interpretation and decision

- The AVX2 path is slower than scalar at every tested size on both runners. Do not select it as an acceleration path in its current form.
- Exact equality validates the arithmetic transformation, but correctness does not imply performance.
- Scalar nibble extraction and temporary-buffer writes likely dominate enough to erase the SIMD multiply/accumulate benefit. This is a hypothesis to test with profiling, not a proven attribution.
- Next experiment: vectorize nibble extraction and sign extension (load packed bytes, mask low/high nibbles, widen and interleave), fuse this with multiply/accumulate where practical, and avoid writing a full decoded scratch array. Compare complete packed-input dot-product latency against the scalar baseline, with exact checks and multiple working-set sizes.
- Keep the previous staged multi-output GEMM as the stronger current direction; do not conflate its results with this slower standalone dot-product kernel.

This is a bounded microbenchmark, not a transformer or MoE inference result. Only within-runner ratios are compared.


## Fresh staged AVX2 GEMM confirmation — run 30

Run: GitHub Actions run `52050171070`, commit `9b64ed669874e9c7bcb55b50fe8cba2f4d4ca95a`. All four runner jobs completed successfully. Every tested staged GEMM output matched the packed reference.

For the best tested 8x8 output tile / K=32 configuration at 256³:

| Runner | Staged scalar | Staged AVX2 | AVX2 vs staged scalar | Packed reference vs AVX2 |
|---|---:|---:|---:|---:|
| Ubuntu 22.04 AVX2 | 13.249 ms | 9.28964 ms | 1.43× | 8.90× |
| Ubuntu 24.04 AVX2 | 5.49637 ms | 5.05396 ms | 1.09× | 11.71× |

This reinforces the current direction: tile reuse plus multiple output accumulators is more promising than the standalone AVX2 maddubs dot path. The latter remained slower than scalar on these same runner types. Results are hosted-runner microbenchmarks, not neural inference measurements.

## Independent four-runner computation and artifact message exchange

The new runner fabric proof of concept was run twice successfully:

- Run [`52050167435`](https://github.com/pirateal/MatrixFlow/actions/runs/52050167435)
- Run [`52050170994`](https://github.com/pirateal/MatrixFlow/actions/runs/52050170994)

Each run used one coordinator, four independent worker jobs across Ubuntu 22.04/24.04, and a separate aggregator. The coordinator's manifest crossed to each worker via a GitHub Actions artifact; each worker returned a disjoint result shard; the aggregator downloaded all shards and independently checked every row against a serial reference.

Both runs reported `fabric_workers=4 rows_verified=512 matrix_elements=262144 exact_reference=PASS coverage=PASS result=PASS`. This is the first demonstrated four-runner data exchange and distributed computation in this branch. It uses artifact-backed store-and-forward messaging, not direct peer TCP, and does not yet establish a speedup. The next test should measure artifact transfer and wall-clock costs against a single-runner baseline.

## Fused AVX2 nibble-unpack dot kernel — validation queued

A new kernel was added at `experiments/cpu_lattice_lab/fused_avx2_int4_dot.cpp`. It expands low and high signed nibbles directly into AVX2 registers, performs pairwise multiply-accumulate in vector registers, and avoids a decoded scratch buffer. Workflow run [#52050377596](https://github.com/pirateal/MatrixFlow/actions/runs/52050377596) is queued/running to compile and test 65,536, 1,048,576 and 16,777,216 values on the portable and AVX2 runner variants. No performance claim is made until that run completes.


## Fused AVX2 in-register INT4 unpack + dot — run 34 preliminary result

Run: GitHub Actions run [`52050377596`](https://github.com/pirateal/MatrixFlow/actions/runs/52050377596). All four runner jobs completed successfully; both AVX2 jobs compiled the fused kernel and all three sizes matched the scalar checksum exactly.

| Runner | Values | Scalar packed dot | Fused AVX2 | Measured ratio |
|---|---:|---:|---:|---:|
| Ubuntu 22.04 AVX2 | 65,536 | 0.314368 ms | 0.003507 ms | 89.64× |
| Ubuntu 22.04 AVX2 | 1,048,576 | 5.08129 ms | 0.056084 ms | 90.60× |
| Ubuntu 22.04 AVX2 | 16,777,216 | 81.3854 ms | 0.905402 ms | 89.89× |
| Ubuntu 24.04 AVX2 | 65,536 | 0.312638 ms | 0.003782 ms | 82.66× |
| Ubuntu 24.04 AVX2 | 1,048,576 | 5.1279 ms | 0.059852 ms | 85.68× |
| Ubuntu 24.04 AVX2 | 16,777,216 | 82.3738 ms | 1.01407 ms | 81.23× |

The fused kernel expands low/high signed nibbles in AVX2 registers, accumulates pairwise products in vector registers, and avoids decoded scratch arrays. All six AVX2 comparisons report `correctness=PASS` with checksums identical to scalar. The portable jobs correctly report the AVX2 path as not built.

These are unusually large gains for this packed-dot microbenchmark, so treat them as a promising primitive result, not a general 80–90× application speedup. The scalar baseline performs per-element nibble extraction and is not an optimized vector baseline; next compare against pre-unpacked compiler-vectorized INT8/INT16 dot kernels and measure a fused multi-output GEMM. Run 34 emitted two compiler warnings (misleading indentation and an unused constant); both are being cleaned up, and a warm-up is being added before the next repeat. The next run must confirm the ratios before they are promoted as stable.


## Fused AVX2 dot repeat with warm-up — run 40

Run [`52050600212`](https://github.com/pirateal/MatrixFlow/actions/runs/52050600212) completed successfully on all four runner variants after adding one untimed warm-up before each median sample set. Both AVX2 runners passed exact scalar checksum comparison at all sizes.

| Runner | Values | Scalar median | Fused AVX2 median | Speedup |
|---|---:|---:|---:|---:|
| Ubuntu 22.04 AVX2 | 65,536 | 0.315340 ms | 0.003516 ms | 89.69× |
| Ubuntu 22.04 AVX2 | 1,048,576 | 5.10978 ms | 0.056937 ms | 89.74× |
| Ubuntu 22.04 AVX2 | 16,777,216 | 81.3508 ms | 0.917486 ms | 88.67× |
| Ubuntu 24.04 AVX2 | 65,536 | 0.253327 ms | 0.002674 ms | 94.74× |
| Ubuntu 24.04 AVX2 | 1,048,576 | 4.18437 ms | 0.042253 ms | 99.03× |
| Ubuntu 24.04 AVX2 | 16,777,216 | 66.5259 ms | 0.658781 ms | 100.98× |

This repeat confirms the large ratio is not solely a first-sample/warm-up artifact. However, the comparison remains against a scalar per-nibble reference; it must not be generalized to arbitrary workloads. The next fair comparison is against a compiler-vectorized unpacked INT8 dot and a fused multi-output INT4 GEMM. Run 40 had one remaining unused-variable warning; a cleanup commit is queued for warning-free confirmation.

## All-to-all runner exchange — run 4

Run [`52050504656`](https://github.com/pirateal/MatrixFlow/actions/runs/52050504656) passed the expanded distributed topology: four compute workers, four independent peer-receiver jobs, and one final aggregator. Every peer receiver downloaded and validated all four worker result artifacts. All peer jobs and the aggregator completed successfully; the aggregate covered all 512 rows and 262,144 matrix elements with exact serial-reference agreement. This confirms cross-runner all-to-all fan-out through the artifact relay, but not direct TCP between hosted runners or a speedup claim.


## Warning-clean fused AVX2 confirmation — run 41

Run [`52050660748`](https://github.com/pirateal/MatrixFlow/actions/runs/52050660748) passed all four Ubuntu 22.04/24.04 portable/AVX2 jobs after removing the final unused constant. Both AVX2 jobs compiled without kernel warnings and passed exact checksums at all sizes.

| Runner | 65,536 values | 1,048,576 values | 16,777,216 values |
|---|---:|---:|---:|
| Ubuntu 22.04 AVX2 | 97.58× | 103.05× | 101.84× |
| Ubuntu 24.04 AVX2 | 87.02× | 88.45× | 89.34× |

These are ratios against the scalar packed-nibble reference on the same runner, with warm-up excluded from timing. They validate the fused kernel's arithmetic and repeatability on these hosted CPUs. They are not yet a fair comparison to an optimized unpacked SIMD dot product or end-to-end GEMM; those are the next comparison gates.


## Four-runner split-K all-reduce — run 6

Run [`52050716387`](https://github.com/pirateal/MatrixFlow/actions/runs/52050716387) completed successfully. The distributed workload now partitions the reduction axis: each of four workers computes partial dot products for all 512 output rows over its own 128-column slice. Four peer-receiver jobs each download all four partial-result artifacts, reduce them, and independently verify the complete output against the serial reference. A separate aggregator repeats the reduction.

All four worker jobs, all four peer-receiver jobs, and the aggregator succeeded. Each peer reported `received_and_verified=4`; the reducer reported `rows_reduced=512 partial_terms=262144 exact_reference=PASS all_shards=PASS result=PASS`. This is a stronger distributed-compute proof than the earlier disjoint-row split because the final result requires partial contributions from every worker. Transport remains artifact-backed store-and-forward; no direct peer TCP or speedup claim is made yet.


### Second warning-free confirmation — run 43

Run [`52050740123`](https://github.com/pirateal/MatrixFlow/actions/runs/52050740123) also passed all four portable/AVX2 jobs after the CI path-filter cleanup. Both AVX2 jobs again passed exact checksums at all three sizes and emitted no fused-kernel compiler warnings. Observed speedups were 82.69–89.79× across the two hosted AVX2 runner variants. This confirms the fused packed-nibble dot primitive is consistently much faster than this scalar nibble-decoding reference in the tested microbenchmark; it still needs comparison with optimized unpacked SIMD and a GEMM workload.
