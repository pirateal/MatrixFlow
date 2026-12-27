# MatrixFlow silicon benchmark stage — 27 December 2026

## Purpose

This stage measures the resources that the MatrixFlow Distributed Reconfigurable Processor (MF-DRP) can actually use on ordinary x86 hosts. It keeps three quantities separate:

1. **Streaming bandwidth** — copy and triad over increasing working sets.
2. **Dependent-load latency** — shuffled pointer chasing, where each load determines the next address.
3. **Integer compute throughput** — packed signed-INT4 matrix multiplication with pre-generated inputs.

The previous cache-fabric worker used a floating-point dot product and labelled its result effective read bandwidth. That combined memory traffic and arithmetic, so it could not isolate the memory subsystem. The new probe does not use that metric as a bandwidth result.

## New executable probes

### Cache and memory probe

Source: `experiments/cache_fabric/cache_probe_bench.cpp`

It records the CPU model, unique cache instances exposed by Linux sysfs, shared-CPU masks, and AVX2 / AVX-512 feature flags. It then sweeps per-array working sets from 32 KiB to 256 MiB:

- `read_sum`: load and accumulate; useful as a load/reduction measurement, not a pure bandwidth number.
- `copy`: one read plus one write per element.
- `triad`: two reads plus one write per element.
- `pointer_chase`: dependent random loads over 16 KiB to 32 MiB node arrays. The reported ns/load is latency-oriented, not bandwidth.

Each streaming case runs for a bounded interval and reports measured bytes, passes, elapsed time, and checksum. Pointer-chase runs use warm-up plus three timed samples and report the median.

The benchmark never claims that cache can be reserved. The sizes are probe working sets; cache topology and measured latency cliffs are scheduler inputs, not guaranteed cache allocations.

### Packed INT4 compute probe

Source: `experiments/cpu_lattice_lab/int4_gemm_bench.cpp`

The benchmark uses square matrices of 64, 128, 256 and 512. Both operands are signed INT4 values in the range -8..7. B is staged in transposed row-major form so each output dot product reads contiguous packed data.

Input generation, B transpose and packed layout staging happen before the timed kernels. The program reports that preparation time separately.

It compares:

- `scalar_packed`: scalar nibble extraction and signed extension; correctness oracle.
- `unpacked_i8`: pre-staged INT8 values, allowing the compiler to optimize the dot loop.
- `fused_packed_avx2`: AVX2 nibble expansion and multiply-add directly from packed input, without decoded scratch arrays.

All paths use 64-bit output accumulators and compare every output element with the scalar packed reference. The reported GOPS is defined as two operations per multiply-accumulate (multiply + add). Timings include output allocation but exclude input generation and staging. Results are single-threaded per process.

## First local validation

The code was compiled with:

```bash
g++ -O3 -march=native -std=c++17 -Wall -Wextra -Wpedantic experiments/cache_fabric/cache_probe_bench.cpp -o cache_probe_bench
g++ -O3 -march=native -std=c++17 -Wall -Wextra -Wpedantic experiments/cpu_lattice_lab/int4_gemm_bench.cpp -o int4_gemm_bench
./cache_probe_bench 0.04
./int4_gemm_bench 3
```

Both completed successfully in the current tool container. Its visible environment was a KVM virtual machine exposing three vCPUs while reporting an AMD EPYC 9V74 model; AVX2 and AVX-512 VNNI were visible. These measurements are preliminary container results, not bare-metal specifications or guaranteed GitHub-hosted runner performance.

### 512 × 512 × 512 single-thread INT4 result

| Kernel | Median time | Throughput | Relative result |
|---|---:|---:|---:|
| Scalar packed INT4 | 275.997 ms | 0.973 GOPS | reference |
| Pre-staged INT8 | 19.152 ms | 14.016 GOPS | 14.4× vs scalar packed |
| Fused packed AVX2 | 7.125 ms | 37.677 GOPS | 2.69× vs pre-staged INT8 |

All three paths produced the same checksum: `2836178762795063457`. Every output element matched the scalar reference.

The fused AVX2 kernel therefore showed a **2.69× compute-kernel improvement over the pre-staged INT8 loop in this particular virtualised environment**. The 38.7× ratio against the scalar packed oracle is not the preferred headline comparison because the scalar oracle deliberately performs per-element nibble extraction and is not an optimized SIMD baseline.

At this size the input preparation stage took about 2.73 ms and produced 262,144 bytes of packed operands. Preparation is deliberately reported separately; an application-level result must include any packing, transpose, routing and format-conversion work that it actually needs.

### Cache probe sample

For the 256 MiB per-array working set in the same environment, the probe recorded approximately 18.92 GB/s for copy and 15.09 GB/s for triad. Dependent-load medians rose from about 1.55 ns at a 16 KiB working set to about 211.82 ns at 32 MiB. Treat these as measurements of this KVM session only; the hosted-runner matrix is needed to characterize the worker pool.

## Hosted runner experiment

Workflow: `.github/workflows/mf-drp-silicon-bench.yml`

The workflow runs one benchmark process at a time on each of four independent hosted runner VMs, saves raw CSV output, and captures `lscpu`, the CPU model, hostname, and compiler version. The aggregation job validates that each worker produced successful cache and INT4 results and creates a combined report artifact.

This is an isolated silicon-characterisation run. It does not yet claim distributed speedup. The next experiment can use the observed per-worker cache, latency and INT4 throughput to choose one logical shard per host, then compare one-, two- and four-host execution using the same total work and an optimized single-host reference.

## Interpretation rules

- Compare fused INT4 with pre-staged INT8, not only with the scalar correctness oracle.
- Compare cache copy/triad separately from read-and-accumulate.
- Treat cache sizes as independent local domains. Do not add their capacities and call the sum a shared cache.
- Report kernel-only and end-to-end times separately.
- Preserve warm-ups, median samples, CPU/ISA details, checksums and exact-reference comparisons.
- Do not infer whole-model inference speedup from a matrix microbenchmark. MoE inference remains a separate validation stage.


## Hosted run #1 — four independent silicon candidates

GitHub Actions run [#52059785482](https://github.com/pirateal/MatrixFlow/actions/runs/52059785482) completed successfully on 27 December 2026. All four candidate VMs, the artifact uploads and the aggregation job passed. The workflow created one candidate artifact per VM plus a combined `mf-drp-hosted-silicon-results` artifact.

All four candidates reported AVX2 and a 32 MiB L3 cache. The hosted VM model strings were:

- Candidate 0: AMD EPYC 9V45 96-Core Processor.
- Candidate 1: AMD EPYC 7763 64-Core Processor.
- Candidates 2 and 3: AMD EPYC 9V74 80-Core Processor.

The VM-visible L3 is 32 MiB on each; the marketing/core-count strings describe the processor model and must not be interpreted as the number of vCPUs allocated to the GitHub job.

### 512³ compute comparison

| Candidate / CPU | Pre-staged INT8 GOPS | Fused packed AVX2 GOPS | AVX2 vs INT8 | Fused median |
|---|---:|---:|---:|---:|
| 0 / EPYC 9V45 | 36.435 | 45.388 | 1.25× | 5.914 ms |
| 1 / EPYC 7763 | 7.779 | 34.289 | 4.41× | 7.829 ms |
| 2 / EPYC 9V74 | 17.920 | 38.754 | 2.16× | 6.927 ms |
| 3 / EPYC 9V74 | 18.196 | 44.088 | 2.42× | 6.089 ms |

The four fused kernels all produced checksum `2836178762795063457`, and each run performed full element-by-element comparison against the scalar packed reference.

The pre-staged INT8 baseline varied substantially between VM CPU models. This is a useful result: the value of a MatrixFlow packed kernel is not just its own instruction throughput; it also depends on the quality of the native compiler baseline and the CPU execution characteristics. Candidate 0's INT8 loop was already fast, leaving only 1.25× for the fused kernel, while candidate 1's baseline was much slower and the fused kernel was 4.41× faster. Do not collapse these into one universal speedup number.

### 256 MiB streaming results

| Candidate | Copy GB/s | Triad GB/s |
|---|---:|---:|
| 0 / EPYC 9V45 | 43.52 | 40.77 |
| 1 / EPYC 7763 | 40.90 | 26.08 |
| 2 / EPYC 9V74 | 29.55 | 36.83 |
| 3 / EPYC 9V74 | 29.12 | 35.28 |

These are single-job STREAM-style measurements, not a theoretical peak and not four nodes sharing RAM. The dependent-load measurements show the expected rise with working-set size, but scheduler placement should use each worker's measured curve rather than one nominal latency number.

### Current conclusion

The first silicon-characterisation stage is complete. MatrixFlow now has:
- a cache topology and working-set latency probe;
- copy/triad bandwidth measurements distinct from arithmetic-heavy reductions;
- a packed signed-INT4 512³ GEMM with scalar, staged INT8 and fused AVX2 implementations;
- exact per-element numerical comparison across all tested hosts;
- a reproducible four-VM Actions workflow and archived raw outputs.

This proves that the AVX2 packed kernel can obtain materially different benefits on different x86 worker types. It does **not** yet prove a four-host speedup: each candidate ran the full benchmark independently. The next benchmark should assign one output-row shard to each host, use the same total 512³ workload, measure compute overlap, reassemble outputs, and compare against a single-host full-matrix run. Artifact transfer and coordination must be timed separately from kernel compute.


## Hosted run #2 — controlled four-host distributed INT4 GEMM

GitHub Actions run [#52060282625](https://github.com/pirateal/MatrixFlow/actions/runs/52060282625) completed successfully on 27 December 2026. All four worker jobs and the coordinator aggregation job passed.

This is the first controlled distributed compute-scaling test in MF-DRP:

- Each VM measured its own single-threaded full 512×512×512 fused packed-AVX2 GEMM baseline.
- Each VM then ran exactly one worker process for one disjoint 128-row output shard.
- Four workers ran concurrently on four distinct VMs.
- The coordinator validated all four shard packets and reassembled the complete 512×512 output.
- The entire assembled result was compared element-by-element with the full scalar packed-INT4 reference.

### Hosted worker topology

Each hosted VM exposed four logical CPUs (two cores with two threads per core) to the job. The worker benchmark itself is single-threaded.

| Worker / shard | VM CPU model | Full single-host baseline | Shard kernel time per pass |
|---|---|---:|---:|
| 0 / rows 0–127 | AMD EPYC 9V74 80-Core | 6.947743 ms | 2.115161 ms |
| 1 / rows 128–255 | AMD EPYC 7763 64-Core | 7.880636 ms | 2.057313 ms |
| 2 / rows 256–383 | AMD EPYC 9V74 80-Core | 6.949795 ms | 2.124563 ms |
| 3 / rows 384–511 | Intel Xeon 6975P-C | 7.011802 ms | 1.733595 ms |

The full-host baselines are the median fused-AVX2 measurements from the same benchmark executable on each machine. The shard measurement times only the same fused kernel call on its assigned rows, including output allocation. Input generation and packing are performed before the timed region; checksum validation is outside it.

### Scaling result

The coordinator measured a common wall-clock execution interval of **3.020954 seconds** across all four selected workers. Each worker accumulated at least five seconds of kernel-only time across repeated shard passes; the measured common interval proves the selected worker execution windows overlapped.

The slowest shard was worker 2 at **2.124563 ms per pass**. Its own full-matrix baseline was **6.949795 ms**.

\[
\text{compute-only speedup} =
\frac{6.949795\ \text{ms}}{2.124563\ \text{ms}}
= 3.2712\times
\]

For four worker processes this corresponds to approximately **81.8% parallel efficiency** against the matched single-host baseline. The median of the four single-host full-matrix baselines was 6.980799 ms. The coordinator also reported approximately 470.69 full-matrix-equivalent compute passes per second at the slowest-shard rate.

This is a measured compute-only result for this INT4 GEMM and these hosted VMs. It is not a general 3.27× application speedup claim. It is also not a comparison against a four-thread single-host implementation: both the full-host baseline and each distributed worker are single-threaded.

### Exactness and data movement boundaries

The complete output checksum was **`2836178762795063457`**, matching the earlier single-host and silicon-characterisation runs. All four row ranges were present exactly once, all per-shard packet checksums passed, each worker matched its own scalar shard reference, and the coordinator matched every element of the assembled output against the full scalar reference.

The run uses GitHub Actions artifact store-and-forward for the four output packets. Each VM deterministically regenerates the same test inputs locally from the fixed seed, so this run does not yet test input broadcasting, network distribution of model weights, peer-to-peer communication, or transport-inclusive application latency. Artifact transfer, worker startup, local input generation/packing and coordinator validation are excluded from the compute-only speedup.

Cross-host overlap is calculated from worker wall-clock timestamps. It is useful orchestration evidence, but depends on the hosted VMs' clocks being sufficiently synchronized; the numerical correctness result does not depend on those clocks.

### Engineering conclusion

MF-DRP has now demonstrated both:
1. SIMD acceleration within an x86 worker, with fused packed INT4 AVX2 beating a pre-staged INT8 baseline on all four measured VMs.
2. Distributed compute across four distinct VMs, with one logical shard per host, exact output reassembly and 3.27× compute-only scaling against the matched single-host baseline.

The next test should introduce real input/weight distribution and measure the cost of packing, staging, transfer, reduction and output reconstruction separately. A following MoE test can then determine whether routing experts to these worker resources improves end-to-end token throughput, rather than only matrix-kernel throughput.


## Hosted run #3 — homogeneous high-cache four-host INT4 cohort

GitHub Actions run [#52062754487](https://github.com/pirateal/MatrixFlow/actions/runs/52062754487) completed successfully on 27 December 2026. It used the new scout → fingerprint → reject/refill → shard → verify workflow documented in \`docs/MF_DRP_HOMOGENEOUS_COHORT.md\`.

### Selected CPU/cache fingerprint

The scout selected an Intel Xeon 6975P-C cohort after the exact fingerprint appeared on three independent scout VMs. The acquired VMs independently matched:

- Intel family 6, model 173, stepping 1.
- Four logical CPUs, two visible physical cores and one socket per VM.
- 4 MiB aggregate VM-visible L2 (two 2 MiB unified cache instances).
- 480 MiB VM-visible unified L3, shared across guest logical CPUs 0–3.
- AVX2 present; optional AVX-512/VNNI feature-mask bits recorded as diagnostics, not identity gates.

Each selected VM was a separate Ubuntu 24.04 GitHub-hosted runner. Each guest reported 480 MiB of L3, giving an arithmetic sum of 1.875 GiB across the four VM reports. GitHub does not expose physical hypervisor placement, so this sum is not proof of four non-overlapping physical LLCs or exclusive cache reservations. It is not one coherent shared cache.

The workflow sampled 144 acquisition VMs. Eighteen matched the full CPU/cache fingerprint: three assigned to shard 0, four to shard 1, seven to shard 2 and four to shard 3. The coordinator selected four workers with a common execution overlap of **20.527895 seconds**.

### Selected worker measurements

| Shard / rows | Candidate | Fused INT4 AVX2 baseline | Shard kernel per pass |
|---|---:|---:|---:|
| 0 / 0–127 | 116 | 38.445 GOPS | 1.731839 ms |
| 1 / 128–255 | 109 | 38.605 GOPS | 1.749305 ms |
| 2 / 256–383 | 118 | 38.820 GOPS | 1.715299 ms |
| 3 / 384–511 | 111 | 38.611 GOPS | 1.731287 ms |

Each selected worker measured its own single-threaded full-matrix baseline, then computed only its assigned 128 output rows. The coordinator reassembled the 512 × 512 result and checked every output against the full scalar packed-INT4 reference.

### Result

- Workload: 512 × 512 × 512 packed signed-INT4 GEMM (134,217,728 MACs).
- Exact full-result checksum: \`2836178762795063457\`.
- All shard checksums, packet metadata and exact scalar-reference comparisons passed.
- Common execution overlap: 20.527895363 seconds.
- Slowest shard: 1.74930531 ms/pass.
- Matched single-host baseline: 6.953343 ms.
- Median of selected single-host baselines: 6.952796 ms.
- Compute-only speedup: **3.97491676×**.
- Four-worker compute-only efficiency relative to the matched single-thread baseline: approximately **99.4%**.
- Distributed full-matrix equivalents: 571.655499 per second.

This improves on the earlier heterogeneous four-host INT4 result (3.2712×) by matching the worker CPU/cache fingerprint. The speedup is still a kernel-only measurement, not an end-to-end application or NPU result. Discovery, compilation, startup, model/input broadcast, artifact transfer, reduction and coordinator validation are outside the timed kernel comparison. The overlap calculation uses guest wall-clock timestamps and assumes sufficiently synchronized VM clocks; numerical correctness does not depend on clock synchronization.



## Hosted run #4 — homogeneous Xeon 6975P-C at 4096³

GitHub Actions run [#52065850636](https://github.com/pirateal/MatrixFlow/actions/runs/52065850636) completed successfully on 27 December 2026. This run reused the previously acquired CPU/cache fingerprint, avoiding a separate scout batch, and tested a workload 512 times larger in MAC count than the 512³ benchmark.

### Acquisition

The workflow tested 144 fresh Ubuntu 24.04 VMs against the pinned exact fingerprint for Intel Xeon 6975P-C (family 6, model 173, stepping 1), AVX2, four guest logical CPUs, two visible cores, 4 MiB guest-visible L2 and 480 MiB guest-visible L3.

Thirty-two candidates matched and produced valid binary shard packets: shard 0 had 9 candidates, shard 1 had 9, shard 2 had 7, and shard 3 had 7. The coordinator selected one candidate per shard and measured **23.830363 seconds** of common execution overlap.

### Selected workers

| Shard / rows | Candidate | Full 4096³ baseline | Shard kernel per pass |
|---|---:|---:|---:|
| 0 / 0–1023 | 28 | 4,398.412 ms | 1,107.704 ms |
| 1 / 1024–2047 | 33 | 4,435.967 ms | 1,117.968 ms |
| 2 / 2048–3071 | 38 | 4,522.165 ms | 1,128.421 ms |
| 3 / 3072–4095 | 27 | 4,504.069 ms | 1,129.807 ms |

### Result

- Workload: 4096 × 4096 × 4096 signed-INT4 GEMM.
- Total work: 68,719,476,736 MACs.
- Exact full scalar-reference output checksum: 16479496863165681904.
- Common execution overlap: 23.830362999 seconds.
- Slowest shard: 1,129.806538 ms/pass.
- Matched single-host baseline: 4,504.06918 ms.
- Median single-host baseline: 4,470.01819 ms.
- Compute-only speedup: **3.98658445×**.
- Parallel efficiency across four single-threaded worker processes: **99.6646%**.
- Distributed full-matrix equivalents: 0.885107287 per second.

The coordinator verified the complete 4096 × 4096 output element-by-element against the INT64 scalar reference. All four shard packets passed their own scalar shard checks and checksums, and the selected four execution windows overlapped.

### Engineering interpretation

This confirms that the homogeneous four-host result persists when moving from 512³ to 4096³. The worker uses compact binary INT32 result payloads, but all computation and reference comparisons retain INT64 accumulators. The 4096³ output packet is 16,777,296 bytes per selected worker before artifact compression.

The compute-only result excludes candidate probing, compilation, startup, input distribution, artifact transport, and coordinator validation. Inputs are deterministic and regenerated locally by each worker. The experiment does not yet demonstrate live peer-to-peer communication or end-to-end model inference. Cache capacities are guest-visible reports, not exclusive cache reservations or proof of physical hypervisor placement.

