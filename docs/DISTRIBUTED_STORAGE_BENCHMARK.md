# MatrixFlow Distributed Storage Benchmark

Branch: `matrixflow-lfm2-four-host-benchmark-v1`

This experiment measures a shared shard store over four independent GitHub-hosted Ubuntu runners. Runner 4 coordinates; runners 0–3 each run a local authenticated HTTP shard store. The data path uses Pinggy TCP ingress and authenticated, fingerprint-pinned Chisel reverse tunnels. Storage listeners remain bound to worker loopback addresses and are not exposed directly to the internet.

## Benchmark cases

The default distributed run writes and reads a 256 MiB pseudorandom test object in 1 MiB chunks, with 16 concurrent HTTP operations. Workflow dispatch allows objects from 16 MiB to 1 GiB, adjustable chunk size, and adjustable concurrency.

- **Span (4-way stripe):** each chunk is stored on one worker in round-robin order. This maximises usable capacity, but the test deliberately makes worker 0's route unavailable and confirms that chunks held only there cannot be read.
- **Mirror-2:** each chunk is written to two different workers. Replica placement rotates between adjacent workers so all four participate. The benchmark records logical and physical write throughput separately, plus normal read throughput.
- **Failover and rebuild:** the client treats worker 0's route as unavailable. Writes skip that replica and are degraded; reads fall back to the surviving copy. When the route is restored, missing copies are rebuilt to worker 0 and verified. The final restored object must match the original SHA-256.

The failover test currently simulates an unreachable worker route from the controller by pointing that endpoint at a closed local port. This exercises real request failures, replica fallback, degraded writes and reconstruction, but does not power off or destroy the remote worker VM. A separate hard worker-loss test can be added after this transport benchmark is stable.

## Hardware inventory from the first distributed run

Run: https://github.com/pirateal/MatrixFlow/actions/runs/52696884699

Four separate workers reported four vCPUs each. Three reported AMD EPYC 9V74/9V45 class CPUs and one reported Intel Xeon 6975P-C. Memory visible to the runner was about 16.5–16.8 GiB per worker.

| Worker | CPU | Free root disk (bytes) | Free (decimal GB) |
|---|---|---:|---:|
| 0 | AMD EPYC 9V74 80-Core | 91,118,161,920 | 91.118 |
| 1 | AMD EPYC 9V45 96-Core | 91,118,231,552 | 91.118 |
| 2 | Intel Xeon 6975P-C | 94,687,240,192 | 94.687 |
| 3 | AMD EPYC 9V45 96-Core | 91,118,063,616 | 91.118 |
| **Total** | **4 workers × 4 vCPU** | **368,041,697,280** | **368.042** |

The free disk is approximately 342.77 GiB across the four workers. The smallest measured worker has approximately 91.118 GB free. At that per-worker capacity:

- 11 similarly provisioned workers would provide approximately 1.002 TB raw.
- 12 workers would provide approximately 1.002 TB usable with single parity (N−1 data capacity).
- 22 workers would be needed for approximately 1 TB usable with two-way mirroring.
  
These estimates are based on measured *free* bytes, not a nominal 100 GB runner disk, and exclude metadata, filesystem reserve, growth headroom, and rebalancing space. With the four current workers, a rough capacity estimate is 368 GB span, 184 GB two-way mirror, and 276 GB for 3+1 parity.

## Layout comparison and failure characteristics

For equal-sized nodes with total raw capacity (N 	imes D):

| Layout | Approximate usable capacity | Node-failure behaviour |
|---|---:|---|
| N-way span | (N 	imes D) | No protection; any missing node can make part of an object unavailable |
| Two-way mirror | (N 	imes D / 2) | One node failure is tolerated for two-copy objects when replicas are on distinct nodes |
| Single parity | ((N-1) 	imes D) | One node failure is tolerated, subject to parity placement and rebuild |

Examples for ten 100 GB devices: span provides about 1,000 GB usable without redundancy; two-way mirror provides about 500 GB; single parity across ten nodes provides about 900 GB before metadata and filesystem overhead. For four 100 GB devices the corresponding values are about 400 GB, 200 GB and 300 GB.

## Throughput evidence

The benchmark artifact reports:

- logical and physical write throughput in MiB/s;
- logical read throughput in MiB/s;
- operation latency percentiles (p50 and p95);
- completed and failed chunk operation counts;
- mirror fallback reads and rebuilt copies;
- whole-object SHA-256 checks for normal read, failover read and post-rebuild read;
- each worker's measured free disk capacity, CPU architecture/model and memory snapshot.

The local loopback integration test validates span, mirror, failover and rebuild semantics before the same client is run against the four remote worker endpoints. Loopback figures are not presented as distributed throughput. No remote throughput figures are published here until the completed run artifact confirms the measurements and checksums.

## Persistence and scale-out

GitHub-hosted runner disks are ephemeral and are destroyed after jobs end. This experiment measures real cross-runner transport and placement behaviour; it does not create a persistent 368 GB or 1 TB disk. A durable MatrixFlow pool needs persistent self-hosted workers or dedicated storage nodes, plus controller-managed node identity, health checks, placement, rebalancing, checksums, repair queues and restart-safe metadata.

The storage protocol is architecture-independent, so an eventual warm pool can mix x86-64 and ARM64 nodes. For model loading, the natural next step is to cache immutable model chunks in the pool, verify them once, and stage only the needed chunks to inference workers. We should compare direct model downloads with pooled fetch and local cache hit rates before claiming that distributed storage speeds model loading.

## Workflow and status

The five-runner workflow is `.github/workflows/matrixflow-distributed-storage-benchmark.yml`. It is separate from the long LFM2/llama.cpp workflow so storage tests do not spend time compiling the inference engine or downloading the large model.

First distributed storage run: https://github.com/pirateal/MatrixFlow/actions/runs/52696884699

No changes are merged to `main`.
