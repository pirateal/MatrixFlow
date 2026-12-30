# MatrixFlow Distributed Storage Benchmark

Branch: \`matrixflow-distributed-storage-benchmark-v1\`

This experiment benchmarks four independent storage nodes through authenticated Pinggy TCP ingress and Chisel reverse tunnels. Shard HTTP servers bind only to worker loopback addresses. Each worker has a unique 256-bit bearer token, encrypted to a per-run RSA public key before it is uploaded as a short-lived Actions artifact. The controller decrypts the tokens into a temporary Chisel auth file and pins the Chisel server fingerprint.

## Layouts compared

| Layout | Placement | Usable capacity | One-node loss |
|---|---|---:|---|
| Span / JBOD | Sequentially fill node extents | 100% raw | No; data on the missing node is lost |
| Stripe / RAID 0 | Interleave chunks across nodes | 100% raw | No; the full logical object becomes unavailable |
| Mirror 2 | Two copies on paired nodes | 50% raw | Yes; each chunk has a second copy |
| Single parity | Rotating XOR parity across N nodes | (N-1)/N raw | Yes; reconstruct one missing shard per stripe |

For four equal 100 GB nodes, nominal capacity is 400 GB span/stripe, 200 GB mirror, or 300 GB single parity. For ten equal 100 GB nodes, it is 1,000 GB span/stripe, 500 GB mirror, or 900 GB parity. To reach 1 TB *usable* from 100 GB nodes, the nominal node counts are 10 for span/stripe (no redundancy), 20 for two-way mirroring, and 11 for single parity.

All GB values use decimal units (1 GB = 1,000,000,000 bytes). The workflow reports actual runner free space separately; the 100 GB/node figures are planning projections, not claims about GitHub-hosted disk allocation.

## Measurements

- Sequential write and read throughput for all four layouts, using random data and SHA-256 verification.
- Physical bytes written, including mirror/parity overhead, and logical MiB/s.
- Single-node loss tests for each node. The client blacklists one node at a time so reads cannot silently use it.
- Degraded read throughput for mirror/parity and expected data-unavailable results for span/stripe.
- Per-runner root-disk total/free bytes and capacity projections for measured runners and a 10 × 100 GB scenario.

The failover test forces one node endpoint to refuse connections, then verifies that mirror reads use the alternate copy and parity reads reconstruct the missing shard. It tests the real client transport-error path but does not terminate the GitHub runner or Chisel process; physical process/tunnel termination remains a later extension.

## Limits and interpretation

GitHub-hosted runners are ephemeral. The benchmark proves cross-runner placement, throughput, checksums, and single-node recovery during one workflow run; it does not provide durable storage after jobs are destroyed. A persistent pool requires persistent self-hosted workers or external storage nodes, a durable controller/manifest, and background repair/rebalancing.

The HTTP shard service is a prototype, not a mounted filesystem. It has atomic shard writes, request checksums, per-node bearer authentication, bounded shard size, and safe relative-key validation. It does not yet implement POSIX locking, cross-node rename consistency, concurrent writers, quotas, scrubbing, or automatic repair.

No validation emails are configured. This branch is experimental and is not merged to \`main\`.


## Cache and network bottleneck isolation

The follow-on probe records the CPU cache topology on every runner and measures sequential-read bandwidth at 32 KiB, 256 KiB, 1 MiB, 4 MiB, 16 MiB and 64 MiB working-set sizes using a small native C loop. This distinguishes cache-sized working sets from DRAM-sized ones; it is not presented as application throughput.

The controller also probes each worker through the same Pinggy + Chisel reverse tunnel + authenticated HTTP shard endpoint, using persistent HTTP connections and 64 KiB, 1 MiB and 4 MiB payloads. Each PUT and GET is timed separately and SHA-256 verified. Compare these numbers with local cache bandwidth and the full layout benchmark:

- Fast local cache, slow tunneled PUT/GET: network/tunnel or HTTP service is the limiting layer.
- Fast tunneled PUT/GET, slow full layout: client serialization, chunk scheduling, parity/mirroring overhead, or disk service is implicated.
- Similar local working-set performance across cache sizes: likely memory/DRAM bandwidth rather than an L3-resident result.

The current storage client serializes requests per node over one HTTP/1.1 connection. This probe intentionally establishes a baseline before changing to connection pools or parallel streams; a later experiment should compare 1, 2, 4 and 8 concurrent streams per worker. The C cache probe is a read-bandwidth microbenchmark and does not imply that remote storage data is resident in L3.
