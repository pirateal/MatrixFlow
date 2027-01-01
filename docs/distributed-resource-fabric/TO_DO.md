# Unified Distributed Resource Fabric — Performance Evaluation Backlog

**Status:** Evaluation-first implementation track. Existing distributed execution and storage are treated as working foundations; this track measures them, identifies bottlenecks, and improves throughput without replacing working components.

**Isolation:** `matrixflow-unified-resource-fabric-v1`, based on `matrixflow-distributed-storage-model-cache-v1`. Do not merge to `main` without explicit approval.

## Mission

Use eight independent Ubuntu runner hosts as one coordinated compute fabric: up to four CPU threads per host (32 total) and eight separately owned memory pools. Improve useful work completed per second while preserving correctness, data integrity, resilience, and resource fairness.

**Important memory model:** RAM is physically local to each host. The fabric exposes a distributed address/placement model, not the fiction of one flat low-latency RAM pool. Local memory, remote memory, replicated data, and durable storage must have explicit semantics and measured costs.

## Work queue (execute in order)

### P0 — Establish trustworthy performance baselines
- [ ] Run an eight-host / four-thread-per-host qualification (32 worker threads total).
- [ ] Measure per-host CPU throughput, memory bandwidth, memory capacity/pressure, network transfer throughput, round-trip latency, and artifact/control-plane overhead.
- [ ] Compare one host × four threads against 2, 4, and 8 hosts; report scaling efficiency and the point where communication dominates.
- [ ] Record runner OS, architecture, CPU model, visible CPU count, RAM, and cache topology where available.
- [ ] Verify every result with deterministic checksums; publish machine-readable JSON plus a concise report.

### P1 — Distributed memory manager
- [ ] Define a node inventory and memory-pool registry: node ID, total/available bytes, NUMA/cache metadata, health, and lease epoch.
- [ ] Implement explicit allocation policies: local-first, shard, replicate, and spill-to-durable-store.
- [ ] Add remote-memory operations with bounded request sizes, authentication, integrity checks, timeouts, backpressure, and retry-safe request IDs.
- [ ] Measure local versus remote access latency/bandwidth; never present remote RAM as equivalent to local RAM.
- [ ] Add allocation/release leases, node-loss recovery, stale-owner fencing, and memory-pressure eviction.

### P2 — 32-thread scheduler and locality
- [ ] Advertise per-node CPU capacity and reserve at most four worker threads per standard runner.
- [ ] Schedule data-local tasks first; use work stealing only when expected compute benefit exceeds transfer cost.
- [ ] Add queue depth, task duration, bytes moved, cache locality, worker utilization, and idle-time telemetry.
- [ ] Test worker loss, task retry, duplicate delivery, controller restart, and 30-minute runner cycling.
- [ ] Ensure affinity-pinned work is reassigned safely when its owner disappears.

### P3 — Transport and data movement
- [ ] Benchmark direct peer transport against coordinator relay and GitHub artifact/control-plane transfer.
- [ ] Reuse persistent authenticated connections; batch small messages and pipeline large transfers.
- [ ] Add compression only when CPU cost is lower than saved transfer time.
- [ ] Use content-addressed chunks, resumable manifests, SHA-256 verification, and durable replication.
- [ ] Report effective payload bandwidth separately from protocol overhead.

### P4 — Workload qualification
- [ ] CPU-only embarrassingly parallel workload: scale 1/2/4/8 hosts.
- [ ] Memory-sharded workload: allocate and process shards across all eight local pools; verify reconstruction.
- [ ] Data-local tiled GEMM / FP4 fabric workload: compare single-host and distributed results exactly.
- [ ] Producer/consumer pipeline: overlap compute and transfer, measure stalls and queue depth.
- [ ] Distributed inference only after compute/transfer profiling; compare local inference against sharded execution and quantify synchronization overhead.

### P5 — Optimization tournament
- [ ] Compare static partitioning, dynamic scheduling, work stealing, and locality-aware scheduling.
- [ ] Compare shard sizes and batching thresholds across x86-64 and ARM64 where runners are available.
- [ ] Tune thread count (1/2/4), memory footprint, task granularity, and transfer window.
- [ ] Keep the fastest correct configuration per architecture/workload in a policy registry.
- [ ] Reject optimizations that improve a microbenchmark but reduce end-to-end useful throughput.

## Acceptance gates

1. Eight worker hosts report healthy and unique node identities.
2. Four active compute threads per host are observed where the runner exposes that capacity; actual capacity is recorded rather than assumed.
3. All eight memory shards are independently allocated, read, checksummed, and reconstructed without corruption.
4. Results include 1/2/4/8-host speedup, parallel efficiency, throughput, p50/p95 latency, bytes transferred, and per-host utilization.
5. Failure injection demonstrates retry/recovery without silent data loss or duplicate committed output.
6. CPU-only qualification; no CUDA/GPU dependency.
7. All code and results remain on this isolated branch until reviewed.

## Runner execution rules

- Run independent benchmark lanes in parallel where possible, but avoid competing workloads that distort measurements.
- Upload per-node JSON results and one aggregate report as workflow artifacts.
- Do not claim a performance improvement without a comparable baseline and repeated measurements.
- Treat GitHub Actions artifacts as a benchmark/control-plane exchange, not as a substitute for a persistent low-latency memory network.
