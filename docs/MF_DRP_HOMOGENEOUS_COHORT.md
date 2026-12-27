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

## Expected outputs

The successful run uploads `mf-drp-homogeneous-cohort-results`, containing:

- The chosen target fingerprint and scout observation count.
- The selected candidate ID, runner label, CPU model and VM-visible cache size for each shard.
- The common execution overlap.
- The scalar-reference exactness result, full output checksum and compute-only scaling metrics.

The raw scout and acquisition artifacts are retained separately by GitHub Actions for audit.
