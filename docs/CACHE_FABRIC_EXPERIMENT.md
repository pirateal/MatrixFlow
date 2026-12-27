# MatrixFlow Live CPU Cache Fabric Experiment

**Branch:** `matrixflow-hardware-resource-fabric-v1`  
**First run:** [GitHub Actions run 52106859420](https://github.com/pirateal/MatrixFlow/actions/runs/52106859420)  
**Date:** 2026-12-27

## Objective

Acquire a simultaneous pool of GitHub-hosted CPU runners, inventory their VM-visible CPU cache, and establish a first MatrixFlow computation test on each worker. The long-term target is 2,000,000,000 bytes (2 GB decimal) of aggregate visible L3 cache.

## First measured run

- 16 independent Ubuntu 24.04 hosted runner jobs.
- All 16 worker hardware reports were uploaded and recovered.
- All 16 workers completed the deterministic 16x16 FP4-domain tile test.
- Each runner exposed 4 logical CPUs.
- Reported memory was approximately 15.3–15.6 GiB per worker.
- Aggregate VM-visible L3 inventory: **1,245,708,288 bytes = 1,188 MiB = 1.160 GiB**.
- Progress toward 2 GB decimal: **62.3%**.
- Remaining to target: **754,291,712 bytes**.

### Per-worker cache inventory

| Worker | CPU model | VM-visible L3 |
|---:|---|---:|
| 01 | AMD EPYC 9V74 80-Core Processor | 32 MiB |
| 02 | AMD EPYC 9V74 80-Core Processor | 32 MiB |
| 03 | AMD EPYC 9V74 80-Core Processor | 32 MiB |
| 04 | Intel Xeon 6975P-C | 480 MiB |
| 05 | AMD EPYC 7763 64-Core Processor | 32 MiB |
| 06 | AMD EPYC 7763 64-Core Processor | 32 MiB |
| 07 | AMD EPYC 9V74 80-Core Processor | 32 MiB |
| 08 | AMD EPYC 9V45 96-Core Processor | 32 MiB |
| 09 | Intel Xeon Platinum 8573C | 260 MiB |
| 10 | AMD EPYC 7763 64-Core Processor | 32 MiB |
| 11 | AMD EPYC 7763 64-Core Processor | 32 MiB |
| 12 | AMD EPYC 9V74 80-Core Processor | 32 MiB |
| 13 | AMD EPYC 9V74 80-Core Processor | 32 MiB |
| 14 | AMD EPYC 9V74 80-Core Processor | 32 MiB |
| 15 | AMD EPYC 9V45 96-Core Processor | 32 MiB |
| 16 | AMD EPYC 9V74 80-Core Processor | 32 MiB |

## Interpretation

1. Runner allocation is heterogeneous even when every job requests the same `ubuntu-24.04` label.
2. Two high-cache Intel hosts contributed 740 MiB combined, approximately 62.3% of the measured pool's L3.
3. The other fourteen workers contributed 448 MiB combined.
4. This confirms that cache-aware runner discovery and ranking is valuable.
5. The reported total is the sum of VM-visible cache capacity while the workers were held active. It is **not** a coherent shared cache and does not prove unique physical-host cache ownership; virtualization and host-level sharing must be treated as unknown.
6. The first experiment measured cache capacity and ran a small FP4 tile correctness test. It did not yet measure cache bandwidth/latency or execute a multi-worker distributed matrix multiplication.

## Follow-up run

A second experiment has been queued with 19 workers and a corrected coordinator. The first coordinator's artifact-polling step did not advance even though all 16 artifacts were visible through the GitHub Actions artifact API. The worker artifacts were recovered and aggregated independently. The revised workflow uses a bounded worker hold and a coordinator delay before artifact download, avoiding that polling dependency.

## MatrixFlow architecture direction

The cache fabric should be treated as a hierarchy of worker-local compute and memory domains:

- Worker-local L1/L2/L3: hottest tile and activation reuse.
- Worker-local RAM: model-weight and activation shard.
- Cross-worker transport: explicit remote tile/weight exchange, checkpoint and result transfer.
- Resource registry: cache size, cache topology, RAM, CPU features, network path, measured throughput and worker lifetime.
- Cache-aware scheduler: place repeated work on the worker that owns the relevant tile; avoid remote transfers when the communication cost exceeds recomputation cost.

For language-model inference, do not claim the sum of L3 caches is one addressable memory. Shard model layers or expert weights across workers, keep each worker's active shard hot in its local cache, and use the existing Petals-style distributed execution/relay path for remote forward passes. GitHub Actions artifacts are suitable for discovery and delayed exchange, not token-by-token inference transport.

## Next acceptance tests

1. Repeat discovery with more simultaneous workers and rank high-cache allocations.
2. Add a cache working-set benchmark across L1/L2/L3/RAM-sized buffers.
3. Add per-worker MatrixFlow tile throughput and deterministic checksums.
4. Execute a distributed tiled matrix workload with a coordinator and compare against one worker.
5. Reuse the existing four-peer Petals inference experiment for a language-model proof, adding per-worker cache-aware placement and end-to-end token timing.
6. Keep measured cache capacity, effective bandwidth, aggregate RAM, and distributed inference speed as separate metrics.
