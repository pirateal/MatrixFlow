# MatrixFlow homogeneous runner cohort

## Objective

Select four independent GitHub-hosted Linux VMs with the same guest-visible CPU and cache topology, then use one VM for each of four disjoint INT4 GEMM output-row shards. A worker is admitted only when its measured fingerprint exactly matches the selected target.

## Workflow

Workflow: `.github/workflows/mf-drp-homogeneous-cohort.yml`

1. **Scout:** launch 16 temporary candidates across the Ubuntu 22.04 and 24.04 hosted-runner pools. Each candidate captures CPU identity, CPUID family/model/stepping, logical and visible-core topology, AVX feature flags, Linux sysfs cache topology, and a fused packed-INT4 AVX2 512³ baseline.
2. **Choose target:** group scouts by an exact SHA-256 fingerprint of the CPU and guest-visible cache signature. A fingerprint must appear at least twice. Rank repeated groups by total VM-visible L3, then median fused INT4 GOPS, then frequency.
3. **Acquire:** launch a bounded sample of 144 fresh candidates (36 attempts assigned to each output shard, evenly split across Ubuntu 22.04 and 24.04). Each candidate independently reprobes its new VM and compares the full fingerprint with the selected target. A mismatch exits before shard execution. An exact match computes only its assigned 128 output rows for 30 seconds and uploads its verified shard packet.
4. **Select cohort:** the coordinator examines all matching shard packets and selects one candidate for each of the four row ranges. It requires the four selected execution windows to overlap in wall-clock time. If multiple candidates qualify for a shard, selection maximises common overlap and then prefers the lower slowest-shard kernel time.
5. **Verify:** the coordinator reassembles the 512 × 512 result and compares every value against the scalar packed-INT4 reference. It also checks shard metadata, row coverage, packet checksums and common overlap.

The acquisition batch is intentionally bounded. When a batch cannot supply four overlapping matches, the workflow fails rather than combining different CPUs or non-overlapping runs; dispatching the workflow again samples a new set of VMs.

## Runner lifecycle

GitHub-hosted jobs receive fresh VMs. A scout VM cannot be held and reused by an acquisition job, and a later job cannot inherit a previous VM. The workflow therefore fingerprints and executes the shard inside the same acquisition job.

A rejected candidate exits promptly. The hosted VM is torn down by GitHub when its job ends; there is no separate power-off operation exposed by this workflow. Accepted candidate VMs are also ephemeral after their jobs complete.

## Fingerprint definition

The exact signature includes:

- Architecture and vendor ID.
- CPU family, model, stepping and model-name string.
- Number of visible logical CPUs, visible physical cores and sockets.
- AVX2 availability (required by this worker kernel).
- Each unique cache descriptor exposed in Linux sysfs: level, type, size, shared-CPU list, line size and associativity.

The probe also records microcode versions, the complete processor flag list, AVX-512F, AVX-512 VNNI and AVX-VNNI visibility, VM-visible aggregate L2/L3 sizes and a fused packed-INT4 AVX2 performance baseline. These optional ISA feature-mask bits are diagnostic only, not part of the exact identity fingerprint: the current MatrixFlow worker kernel requires AVX2 and does not execute AVX-512 or VNNI instructions. Virtualised feature masks can vary between otherwise identical VMs, so treating optional ISA visibility as part of CPU identity can reject a matching CPU/cache topology. Microcode and instantaneous performance are also recorded but are not part of the exact hardware fingerprint.

## Interpretation and limits

- Cache sizes and sharing masks describe the topology visible inside the guest VM. They are not proof of the full physical host cache, exclusive cache ownership, or a cache reservation for MatrixFlow.
- Equal fingerprints do not guarantee equal clocks, thermal conditions, hypervisor placement or host contention. The INT4 baseline and per-shard timings provide a measured performance check, but cannot make the VMs physically identical.
- The experiment uses the existing deterministic local input generation and GitHub Actions artifact store-and-forward. It does not yet measure direct peer-to-peer communication, input broadcast, weight distribution, transfer-inclusive latency or end-to-end model inference.
- The distributed speedup remains a kernel-compute comparison against each selected worker's own single-threaded full-matrix baseline. It is not a general application or NPU speedup claim.
- The 144-candidate acquisition stage is a controlled finite batch, not an unbounded loop. This prevents an accidental open-ended consumption of hosted-runner minutes.

## Measured milestone — 27 December 2026

[GitHub Actions run #8](https://github.com/pirateal/MatrixFlow/actions/runs/52062754487) completed successfully. The archived result artifact is \`mf-drp-homogeneous-cohort-results\`.

### Acquired CPU/cache cohort

The scout selected fingerprint \`2301f58ce01c9aa0e12e08d23638da1480b70f8c5912387003bb7ccf53d8b913\`, observed on three independent scout VMs:

- CPU: Intel(R) Xeon(R) 6975P-C, Intel family 6, model 173, stepping 1.
- Guest-visible topology: 4 logical CPUs, 2 visible physical cores, 1 socket.
- Guest-visible L2: 4 MiB total (two 2 MiB unified instances).
- Guest-visible L3: 480 MiB, one unified cache descriptor shared by logical CPUs \`0-3\`.
- Required AVX2 capability was present. Optional AVX-512/VNNI mask bits were recorded but did not gate identity.

All four selected acquisition VMs independently matched the complete CPU/cache fingerprint. They were separate GitHub-hosted VM instances, all using the Ubuntu 24.04 runner image. Each guest reported 480 MiB of L3; the arithmetic sum of the four guest reports is 1.875 GiB. GitHub does not expose the physical hypervisor placement, so this sum is not proof of four non-overlapping physical LLCs or an exclusive cache allocation per VM. It is not a single coherent or pooled cache.

The acquisition stage sampled 144 VMs and admitted 18 exact fingerprint matches. The accepted matches covered all four shard slots, and the selected four had a common wall-clock execution interval of 20.527895363 seconds.

### Selected workers and compute

| Output rows | Candidate | Fused INT4 AVX2 baseline | Shard time/pass |
|---|---:|---:|---:|
| 0–127 | 116 | 38.445 GOPS | 1.731839 ms |
| 128–255 | 109 | 38.605 GOPS | 1.749305 ms |
| 256–383 | 118 | 38.820 GOPS | 1.715299 ms |
| 384–511 | 111 | 38.611 GOPS | 1.731287 ms |

The four workers calculated one disjoint 128-row output shard each for a 512 × 512 × 512 packed-INT4 GEMM:

- Total work: 134,217,728 MACs.
- Scalar-reference verification: exact for every output element.
- Reassembled output checksum: \`2836178762795063457\`.
- Common execution overlap: 20.527895363 seconds.
- Slowest shard: 1.74930531 ms/pass.
- Matched single-host full-matrix baseline: 6.953343 ms.
- Median single-host baseline: 6.952796 ms.
- Compute-only speedup versus the matched single-host baseline: **3.97491676×**.
- Distributed full-matrix equivalents: 571.655499 per second.

This is a measured distributed kernel result, not an end-to-end application or model-inference speedup. The comparison excludes discovery, compilation, startup, input broadcast, artifact transport, and coordinator reconstruction/validation costs. The VMs are independent cache domains; matching guest-visible topologies does not reserve the physical cache or guarantee identical frequency and host contention.



## Scalable binary worker protocol — 27 December 2026

The v1 512³ worker used decimal text for each INT64 output. That was compact enough for the first proof, but would make packet size grow badly for larger output matrices. The new v2 implementation separates arithmetic precision from wire/storage precision:

- Source: \`experiments/mf_drp_scaling/distributed_int4_gemm_v2.cpp\`.
- Coordinator selector: \`experiments/mf_drp_scaling/cohort_v2.py\`.
- Reusable target: \`experiments/mf_drp_scaling/targets/xeon_6975p_c_480mib.json\`.
- Workflow: \`.github/workflows/mf-drp-homogeneous-4096.yml\`.

The v2 worker accepts power-of-two dimensions from 64 through 8192 and supports disjoint output-row shards. All arithmetic and comparisons use signed INT64. For the signed-INT4 dot product, each product is bounded by 64, so the absolute output bound is at most \(64K\); the packet writer checks that each value fits INT32 before storing the compact payload. The binary packet includes a versioned magic, dimensions, shard identity, row range, pass count, kernel time, wall-clock interval, full-matrix baseline, checksum and packed INT32 payload.

The coordinator checks packet size and metadata, verifies each packet checksum, verifies complete non-overlapping row coverage, reassembles the INT64 output and compares every element against the full scalar INT64 reference. It also requires a positive common wall-clock interval across the four selected workers.

The serial smoke test in workflow run [#52065850636](https://github.com/pirateal/MatrixFlow/actions/runs/52065850636) passed the v2 binary packet round-trip at 128 × 128. That same workflow then reacquired the exact Xeon 6975P-C cohort and completed the 4096 × 4096 × 4096 workload with full coordinator verification. The measured result is recorded below.



## Measured 4096³ homogeneous cohort result — 27 December 2026

GitHub Actions run [#52065850636](https://github.com/pirateal/MatrixFlow/actions/runs/52065850636) completed successfully. The report artifact is \`mf-drp-homogeneous-4096-results\`.

The workflow reused the pinned target profile \`xeon_6975p_c_480mib.json\` and launched 144 fresh Ubuntu 24.04 candidates. **32 candidates** matched the exact Intel Xeon 6975P-C CPU/cache fingerprint and successfully produced binary shard packets:

| Shard | Exact-match packets |
|---:|---:|
| 0 | 9 |
| 1 | 9 |
| 2 | 7 |
| 3 | 7 |
| **Total** | **32** |

The selector chose one worker for each row range and required a positive shared execution interval. The selected VMs all matched the Xeon 6975P-C fingerprint with 480 MiB guest-visible L3, 4 MiB guest-visible L2, four logical CPUs and two visible physical cores.

### Selected 4096³ workers

| Shard / rows | Candidate | Full-matrix baseline | Shard kernel per pass |
|---|---:|---:|---:|
| 0 / 0–1023 | 28 | 4,398.412 ms | 1,107.704 ms |
| 1 / 1024–2047 | 33 | 4,435.967 ms | 1,117.968 ms |
| 2 / 2048–3071 | 38 | 4,522.165 ms | 1,128.421 ms |
| 3 / 3072–4095 | 27 | 4,504.069 ms | 1,129.807 ms |

### Exact result and scaling

- Workload: 4096 × 4096 × 4096 packed signed-INT4 GEMM.
- Total work: 68,719,476,736 MACs.
- Full output: 4096 × 4096 values, each checked against the INT64 scalar reference.
- Exact output checksum: \`16479496863165681904\`.
- Common worker execution overlap: 23.830362999 seconds.
- Slowest shard: 1,129.806538 ms/pass.
- Matched full single-host baseline: 4,504.06918 ms.
- Median of selected full single-host baselines: 4,470.01819 ms.
- Compute-only speedup: **3.98658445×**.
- Four-worker compute-only efficiency: **99.6646%**.
- Distributed full-matrix equivalents: 0.885107287 per second.

The coordinator reported \`MF_DRP_INT4_V2_REFERENCE=EXACT\`, \`MF_DRP_INT4_V2_COMMON_OVERLAP=PASS\` and \`MF_DRP_INT4_V2=PASS\`.

### What this establishes

The homogeneous cohort result is not limited to the cache-small 512³ case. The same pinned Xeon profile sustained an exactly verified four-way row partition at 4096³, with essentially fourfold kernel-compute scaling.

The v2 packets use checked INT32 payload values after INT64 computation. Each selected packet is 16,777,296 bytes before artifact compression. Thirty-two matching candidates produced packets, allowing the coordinator to choose an overlapping set with the lowest slowest-shard time.

This remains a compute-only, artifact-relayed experiment. The input matrices are regenerated locally from the deterministic seed; the workflow does not yet stream the input operands to workers, measure peer links, or include artifact transfer/startup/reconstruction in the speedup. Each GitHub-hosted VM is ephemeral and is released when its job ends. Cache figures remain guest-visible topology, not exclusive physical cache reservations.

## Expected outputs

The successful run uploads `mf-drp-homogeneous-cohort-results`, containing:

- The chosen target fingerprint and scout observation count.
- The selected candidate ID, runner label, CPU model and VM-visible cache size for each shard.
- The common execution overlap.
- The scalar-reference exactness result, full output checksum and compute-only scaling metrics.

The raw scout and acquisition artifacts are retained separately by GitHub Actions for audit.
