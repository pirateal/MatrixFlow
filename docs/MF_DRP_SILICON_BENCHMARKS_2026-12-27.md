# MatrixFlow silicon benchmark stage — 27 December 2026

## Purpose

This stage measures the resources that the MatrixFlow Distributed Reconfigurable Processor (MF-DRP) can actually use on ordinary x86 hosts. It keeps three quantities separate:

1. **Streaming bandwidth** — copy and triad over increasing working sets.
2. **Dependent-load latency** — shuffled pointer chasing, where each load determines the next address.
3. **Integer compute throughput** — packed signed-INT4 matrix multiplication with pre-generated inputs.

The previous cache-fabric worker used a floating-point dot product and labelled its result effective read bandwidth. That combined memory traffic and arithmetic, so it could not isolate the memory subsystem. The new probe does not use that metric as a bandwidth result.

## New executable probes

### Cache and memory probe

Source: \`experiments/cache_fabric/cache_probe_bench.cpp\`

It records the CPU model, unique cache instances exposed by Linux sysfs, shared-CPU masks, and AVX2 / AVX-512 feature flags. It then sweeps per-array working sets from 32 KiB to 256 MiB:

- \`read_sum\`: load and accumulate; useful as a load/reduction measurement, not a pure bandwidth number.
- \`copy\`: one read plus one write per element.
- \`triad\`: two reads plus one write per element.
- \`pointer_chase\`: dependent random loads over 16 KiB to 32 MiB node arrays. The reported ns/load is latency-oriented, not bandwidth.

Each streaming case runs for a bounded interval and reports measured bytes, passes, elapsed time, and checksum. Pointer-chase runs use warm-up plus three timed samples and report the median.

The benchmark never claims that cache can be reserved. The sizes are probe working sets; cache topology and measured latency cliffs are scheduler inputs, not guaranteed cache allocations.

### Packed INT4 compute probe

Source: \`experiments/cpu_lattice_lab/int4_gemm_bench.cpp\`

The benchmark uses square matrices of 64, 128, 256 and 512. Both operands are signed INT4 values in the range -8..7. B is staged in transposed row-major form so each output dot product reads contiguous packed data.

Input generation, B transpose and packed layout staging happen before the timed kernels. The program reports that preparation time separately.

It compares:

- \`scalar_packed\`: scalar nibble extraction and signed extension; correctness oracle.
- \`unpacked_i8\`: pre-staged INT8 values, allowing the compiler to optimize the dot loop.
- \`fused_packed_avx2\`: AVX2 nibble expansion and multiply-add directly from packed input, without decoded scratch arrays.

All paths use 64-bit output accumulators and compare every output element with the scalar packed reference. The reported GOPS is defined as two operations per multiply-accumulate (multiply + add). Timings include output allocation but exclude input generation and staging. Results are single-threaded per process.

## First local validation

The code was compiled with:

\`\`\`bash
g++ -O3 -march=native -std=c++17 -Wall -Wextra -Wpedantic experiments/cache_fabric/cache_probe_bench.cpp -o cache_probe_bench
g++ -O3 -march=native -std=c++17 -Wall -Wextra -Wpedantic experiments/cpu_lattice_lab/int4_gemm_bench.cpp -o int4_gemm_bench
./cache_probe_bench 0.04
./int4_gemm_bench 3
\`\`\`

Both completed successfully in the current tool container. Its visible environment was a KVM virtual machine exposing three vCPUs while reporting an AMD EPYC 9V74 model; AVX2 and AVX-512 VNNI were visible. These measurements are preliminary container results, not bare-metal specifications or guaranteed GitHub-hosted runner performance.

### 512 × 512 × 512 single-thread INT4 result

| Kernel | Median time | Throughput | Relative result |
|---|---:|---:|---:|
| Scalar packed INT4 | 275.997 ms | 0.973 GOPS | reference |
| Pre-staged INT8 | 19.152 ms | 14.016 GOPS | 14.4× vs scalar packed |
| Fused packed AVX2 | 7.125 ms | 37.677 GOPS | 2.69× vs pre-staged INT8 |

All three paths produced the same checksum: \`2836178762795063457\`. Every output element matched the scalar reference.

The fused AVX2 kernel therefore showed a **2.69× compute-kernel improvement over the pre-staged INT8 loop in this particular virtualised environment**. The 38.7× ratio against the scalar packed oracle is not the preferred headline comparison because the scalar oracle deliberately performs per-element nibble extraction and is not an optimized SIMD baseline.

At this size the input preparation stage took about 2.73 ms and produced 262,144 bytes of packed operands. Preparation is deliberately reported separately; an application-level result must include any packing, transpose, routing and format-conversion work that it actually needs.

### Cache probe sample

For the 256 MiB per-array working set in the same environment, the probe recorded approximately 18.92 GB/s for copy and 15.09 GB/s for triad. Dependent-load medians rose from about 1.55 ns at a 16 KiB working set to about 211.82 ns at 32 MiB. Treat these as measurements of this KVM session only; the hosted-runner matrix is needed to characterize the worker pool.

## Hosted runner experiment

Workflow: \`.github/workflows/mf-drp-silicon-bench.yml\`

The workflow runs one benchmark process at a time on each of four independent hosted runner VMs, saves raw CSV output, and captures \`lscpu\`, the CPU model, hostname, and compiler version. The aggregation job validates that each worker produced successful cache and INT4 results and creates a combined report artifact.

This is an isolated silicon-characterisation run. It does not yet claim distributed speedup. The next experiment can use the observed per-worker cache, latency and INT4 throughput to choose one logical shard per host, then compare one-, two- and four-host execution using the same total work and an optimized single-host reference.

## Interpretation rules

- Compare fused INT4 with pre-staged INT8, not only with the scalar correctness oracle.
- Compare cache copy/triad separately from read-and-accumulate.
- Treat cache sizes as independent local domains. Do not add their capacities and call the sum a shared cache.
- Report kernel-only and end-to-end times separately.
- Preserve warm-ups, median samples, CPU/ISA details, checksums and exact-reference comparisons.
- Do not infer whole-model inference speedup from a matrix microbenchmark. MoE inference remains a separate validation stage.
