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


## Eight-node cache and RAID experiment

The eight-runner topology assigns nodes 0–6 as authenticated reverse-tunnel storage workers and node 7 as the controller plus its own local shard-store member. This keeps the controller's measured large L3 machine inside the eight-member data pool. The controller is not a ninth machine.

The eight-node layout uses one-megabyte chunks for the initial 8 MiB smoke object and an 8 MiB failover fixture, ensuring every member has a shard in the test. The experiment measures:

- Each runner's cache-sized and DRAM-sized native read working sets, including 128, 256 and 512 MiB tests around the controller's reported 260 MiB L3.
- Each member's authenticated HTTP PUT and GET through the same tunnel, at 1, 2, 4 and 8 concurrent streams, with SHA-256 verification.
- The eight-member span, stripe, two-way mirror and 7+1 XOR parity layouts, plus one-node loss behavior.

The current shard service is a threaded HTTP server, but its durable PUT path fsyncs each individual shard. That cost is intentionally retained for the first diagnostic baseline. If single-stream network throughput is poor while local cache bandwidth is high, compare the per-node service and tunnel results before changing durability. A later cache-tier design should stage hot chunks in bounded RAM buffers, batch writes and flushes, and expose explicit durability barriers. L3 itself is hardware-managed: software can shape working-set size and reuse, but cannot reserve or directly address a specific CPU's L3 cache.

GitHub-hosted runner disks are ephemeral. This eight-node run proves temporary distributed RAID behavior and performance only; durable storage requires persistent hosts or attached persistent volumes.


## MatrixFlow network-fabric packet and concurrency probe

The network-fabric probe separates transport throughput from shard disk durability. The authenticated shard service exposes two benchmark-only endpoints: `PUT /v1/ingest` consumes and SHA-256 verifies a body without writing it to disk; `GET /v1/stream/{bytes}` streams deterministic bytes and supplies their SHA-256 digest. Both endpoints require the node bearer token and enforce the 64 MiB request cap.

The controller sweeps 64 B, 256 B, 512 B, 1 KiB, 4 KiB, 16 KiB, 64 KiB, 256 KiB, 1 MiB, 4 MiB and 16 MiB application payloads with 1, 2, 4, 8 and 16 concurrent connections, three repetitions, separately in each direction. Results include median wall time, aggregate MiB/s, stream time and checksum verification. This is an application-payload sweep, not a claim that each payload is one IP packet.

The current topology is hub-and-spoke: seven workers connect outbound to the controller's authenticated reverse-tunnel ingress. The controller can therefore measure seven worker paths in both directions, but it cannot claim a full 56-link worker-to-worker mesh. Peer-to-peer measurements require a later worker ingress/rendezvous design. The Pinggy relay remains part of this measurement, so the result characterizes the complete available path, not a direct physical link.

The probe's ingest/stream endpoints are diagnostic-only and do not persist data. Compare these results with the existing shard PUT/GET benchmark to isolate relay/transport throughput from filesystem writes, fsync, and RAID layout overhead.


### Network fabric sweep lifecycle correction

The initial 11-size × 5-concurrency × 3-repeat sweep was run serially across seven workers. Its controller job exceeded the workers' 300-second keepalive, so later connection-refused results measured expired worker services rather than transport limits. The first correction still overloaded the shared relay: up to 56 TCP transfers could be active simultaneously. The next revision limits each worker to 1/2/4 streams, caps aggregate active transfers at 12 across all workers, and removes the 16 MiB stress case. Worker services remain alive for 20 minutes. Controller-local loopback measurements are diagnostic only and must not be reported as remote network throughput.
