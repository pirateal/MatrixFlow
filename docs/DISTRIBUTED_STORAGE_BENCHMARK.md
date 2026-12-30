# MatrixFlow Distributed Storage Benchmark

Branch: \`matrixflow-lfm2-four-host-benchmark-v1\`

This experiment measures a shared shard store over four independent GitHub-hosted Ubuntu runners. Runner 4 coordinates; runners 0–3 each run a local authenticated HTTP shard store. The data path is carried through Pinggy TCP ingress and authenticated, fingerprint-pinned Chisel reverse tunnels. Storage listeners remain bound to worker loopback addresses and are not exposed directly to the internet.

## Benchmark cases

The default run writes and reads a 256 MiB pseudorandom test object in 1 MiB chunks, with 16 concurrent HTTP operations. The inputs can be raised to 1 GiB, and both chunk size and concurrency can be changed through workflow dispatch.

- **Span (4-way stripe):** each chunk is stored on one worker in round-robin order. This maximises usable capacity, but the test deliberately makes worker 0's route unavailable and confirms that the chunks held only there cannot be read.
- **Mirror-2:** each chunk is written to two different workers. Replica placement rotates between adjacent workers so all four participate. The benchmark records logical and physical write throughput separately, plus normal read throughput.
- **Failover and rebuild:** the client treats worker 0's route as unavailable. Writes skip that replica and are marked degraded; reads fall back to the surviving copy. When the route is restored, missing copies are rebuilt to worker 0 and verified. The final restored object must match the original SHA-256.
  
The failover test currently simulates an unreachable worker route from the controller by pointing that endpoint at a closed local port. This exercises real request failures, replica fallback, degraded writes and reconstruction, but does not power off or destroy the remote worker VM. A separate hard worker-loss test can be added after this transport benchmark is stable.

## Recorded measurements

The benchmark artifact reports:

- logical and physical write throughput in MiB/s;
- logical read throughput in MiB/s;
- operation latency percentiles (p50 and p95);
- number of completed and failed chunk operations;
- mirror fallback reads and rebuilt copies;
- whole-object SHA-256 checks for normal read, failover read and post-rebuild read;
- each worker's actual free root-disk capacity, CPU architecture/model and memory snapshot.

The local loopback integration test validates the benchmark's span, mirror, failover and rebuild semantics before the same client is run against the four remote worker endpoints. Loopback numbers are not presented as distributed throughput.

## Capacity calculations

Capacity is based on the sum of *measured usable free bytes* on the workers, not a nominal runner specification. The benchmark also estimates how many workers of the smallest observed capacity would be needed for 1,000,000,000,000 raw bytes.

For equal-sized nodes with total raw capacity \(N \times D\):

| Layout | Approximate usable capacity | Node-failure behaviour |
|---|---:|---|
| N-way span | \(N \times D\) | No protection; any missing node can make part of an object unavailable |
| Two-way mirror | \(N \times D / 2\) | One node failure is tolerated for two-copy objects when replicas are on distinct nodes |
| Single parity | \((N-1) \times D\) | One node failure is tolerated, subject to parity implementation and rebuild |

Examples for ten 100 GB devices: span provides about 1,000 GB usable without redundancy; two-way mirror provides about 500 GB; single parity across ten nodes provides about 900 GB before metadata and filesystem overhead. For four 100 GB devices the corresponding values are about 400 GB, 200 GB and 300 GB.

These are layout calculations, not a claim that GitHub runners provide 100 GB of free local storage. Hosted runner disks are ephemeral and are erased after jobs end. The runner benchmark is useful for measuring network and layout behaviour; a persistent 1 TB MatrixFlow pool requires persistent worker machines or durable external storage. A warm pool can later mix x86-64 and ARM64 nodes, provided the storage protocol is architecture independent.

## Workflow

The five-runner workflow is:

\`.github/workflows/matrixflow-distributed-storage-benchmark.yml\`

Run results and full logs are stored in the \`mf-storage-benchmark-results\` artifact. The benchmark is deliberately separate from the long LFM2/llama.cpp workflow so storage tests do not spend time compiling the inference engine or downloading a large model.

First distributed storage run from this branch: [GitHub Actions run 52696884699](https://github.com/pirateal/MatrixFlow/actions/runs/52696884699).

No throughput numbers are recorded in this document until the corresponding artifact confirms all four remote endpoints, checksums, failover and rebuild. No changes are merged to \`main\`.
