# MatrixFlow Network Fabric (MFNF)
## Research project: live communication between heterogeneous workers

**Status:** Research specification and implementation plan  
**Branch:** `mf-network-fabric-research`  
**Parent experiment:** `mf-five-node-linux-lab`  
**Date:** 2026-12-27

---

## 1. Objective

Build a MatrixFlow network fabric that lets independently hosted CPU workers discover one another, establish authenticated live connections across different subnets/NATs/firewalls, exchange work and data while jobs are running, and fall back to relaying when direct peer-to-peer connectivity is impossible.

The target is not merely to upload result files after a job. The target is a live distributed machine:

- workers register and advertise measured hardware capabilities;
- a coordinator schedules tasks and tracks topology;
- workers establish persistent, encrypted data channels;
- large data is partitioned and streamed while computation proceeds;
- workers exchange partial results or intermediate state directly where possible;
- the system measures every route and selects direct, peer-relayed, or central-relay paths automatically.

The NVIDIA NVLink comparison is an architectural inspiration only. Internet-connected CPUs cannot be made equivalent to NVLink: NVLink is a dedicated high-bandwidth, low-latency hardware fabric with tightly integrated device-memory semantics. MFNF can provide a unified communication API and topology-aware scheduling, but it cannot remove WAN latency, routing limits, relay bottlenecks, or the absence of cache-coherent shared memory.

## 2. What the current experiment established

The five-node Linux lab on the parent branch completed successfully:

- four independent worker jobs ran;
- a separate coordinator installed and passed local MPI and ZeroMQ smoke tests;
- a later validation job downloaded four worker artifacts and checked worker IDs and row ranges.

It did **not** yet demonstrate live worker-to-worker network communication. The workers still returned data using the GitHub Actions artifact store. The workers also received different CPU models. This research project addresses the missing network data plane.

## 3. Core design: separate control plane from data plane

MFNF should have two independent planes.

### 3.1 Control plane

Low-volume coordination and membership:

- worker registration and authentication;
- hardware fingerprint and capability advertisement;
- peer address discovery and NAT classification;
- session keys, task leases, topology and health;
- scheduling, cancellation, retry and result acknowledgement.

The coordinator does not need to carry every data byte if direct paths are available.

### 3.2 Data plane

High-volume compute traffic:

- task input blocks and tensor tiles;
- FP4/INT4 packed buffers;
- partial matrix products and reductions;
- intermediate lattice state;
- result blocks and checksums;
- heartbeat and congestion telemetry.

Data plane connections should remain persistent for the lifetime of the worker allocation. Each stream should be independently framed so a large transfer does not block control messages.

### 3.3 Proposed topology

Start with a coordinator-led star, then add peer links selectively.

```
                 Control / Rendezvous
                  +----------------+
                  | MFNF Coordinator|
                  | membership      |
                  | scheduler       |
                  | topology         |
                  +---+----------+---+
                      |          |
          persistent outbound  persistent outbound
             connection           connection
                 |                    |
          +------+-----+        +-----+------+
          | Worker 0   |<------>| Worker 1   |
          | CPU + cache|  peer  | CPU + cache|
          +------+-----+  link +-----+------+
                 |                    |
                 |                    |
          +------+-----+        +-----+------+
          | Worker 2   |<------>| Worker 3   |
          | CPU + cache|  peer  | CPU + cache|
          +------------+        +------------+

   If direct peer links fail, route the affected stream through
   a relay. Coordinator and relay can be separate services.
```

For four workers, a full mesh has six peer links. A star has four worker-to-coordinator links. A full mesh can reduce relay hops for worker exchanges, but it increases connection count, discovery work, and resource use. Do not enable all-to-all by default. Let the scheduler create peer links only for workers with recurring data dependencies.

## 4. Connectivity strategy: direct first, relay always available

A single transport will not work on every network. Use a connection state machine.

1. **Outbound bootstrap:** Every worker opens an outbound authenticated connection to a public rendezvous endpoint. This works in many NAT environments because workers initiate the connection.
2. **Address discovery:** Record local and observed public address candidates; determine whether UDP is available and whether address/port mappings appear stable.
3. **Direct attempt:** Try authenticated QUIC/UDP peer connectivity and coordinated NAT hole punching where supported.
4. **Overlay fallback:** If direct peer connectivity is not available, use an authenticated WireGuard-style overlay or a managed overlay network.
5. **Relay fallback:** If peer-to-peer routing is still blocked, forward encrypted streams through a reachable relay. Prefer a nearby, adequately provisioned relay.
6. **Path upgrade:** Periodically retry direct connectivity and move the stream without losing task state when a better path becomes available.

The important property is **outbound-first operation**. A worker behind a restrictive firewall does not need to accept an unsolicited inbound connection if it can maintain an outbound session to a rendezvous/relay service.

### Connectivity options to test

| Option | Role in MFNF | Strength | Limitation / test |
|---|---|---|---|
| WireGuard | Encrypted IP overlay between workers and coordinator/relay | Small, fast, authenticated peer identity and IP routing | Direct peer reachability still depends on NAT/firewall; hub relay can become a bottleneck |
| Tailscale | Fast proof-of-concept overlay | Handles direct paths, peer relays and DERP fallback; useful diagnostics | External control plane/service dependency unless self-hosted alternatives are used |
| Headscale + WireGuard clients | Self-hostable coordination control plane | Control of membership and coordination | Must separately plan relay availability and operations |
| libp2p | Candidate for native peer discovery, QUIC and NAT traversal | Peer identity, QUIC streams, hole punching and relay concepts | More moving parts; validate language/runtime support and relay throughput |
| QUIC | Native encrypted multiplexed data transport | Multiple streams, connection migration, UDP transport | UDP may be blocked; QUIC alone does not solve all NAT cases |
| TCP/TLS 1.3 | Broad compatibility fallback | Commonly allowed outbound, easy to proxy | Head-of-line behaviour and relay overhead; benchmark |
| ZeroMQ | Application messaging layer / prototype | Useful request/reply and push/pull patterns | Not a NAT traversal or secure overlay solution by itself |
| MPI | Compute programming model / benchmark | Familiar collective and rank model | MPI smoke test on one host is not proof of multi-host reachability; bootstrap and routing must be solved |
| OpenUCX | Future high-performance transport adapter | Can use TCP, shared memory, RDMA, GPU transports where available | RDMA requires suitable network hardware/fabric; not a magic WAN/NAT solution |

**Recommended first implementation:** use a proven encrypted overlay (WireGuard-based, with Tailscale as the quickest diagnostic/prototype path) to prove live worker addressing. In parallel, prototype a native MatrixFlow session protocol over QUIC with a relay fallback. Do not start by writing a custom VPN, NAT traversal protocol, or cryptographic handshake.

## 5. Relay architecture

A relay is not a failure; it is the connectivity guarantee. It is also a possible performance bottleneck.

Use three connection modes:

- **DIRECT:** worker A sends encrypted data directly to worker B.
- **PEER_RELAY:** an accessible worker or dedicated node forwards traffic between peers.
- **EDGE_RELAY:** a public coordinator-adjacent relay forwards streams when direct routes are impossible.

The rendezvous service should negotiate the route. The relay should forward opaque, authenticated streams and should not need to understand MatrixFlow tensor contents.

For a GitHub-hosted runner experiment, the most reliable initial topology is likely:
- all four workers initiate outbound persistent connections to a small public relay/coordinator;
- the relay pairs worker sessions by authenticated worker ID;
- worker payloads flow through the relay in real time;
- direct peer links are attempted as an optimization, not a prerequisite.

A GitHub Actions job cannot be assumed to have a stable public inbound address or a port that can be opened. Cloudflare Tunnel can provide outbound-origin connectivity for some TCP/HTTP use cases, but it should not be assumed to be a high-throughput general-purpose compute fabric. Measure it before considering it for the data plane.

## 6. What can and cannot resemble NVLink

| NVLink property | MFNF equivalent | Reality |
|---|---|---|
| Device discovery/topology | Worker registry and network graph | Achievable in software |
| Point-to-point links | Direct QUIC/WireGuard peer channels | Achievable where network policy permits |
| Switch fabric | Dedicated relay or routed overlay | Achievable, but adds hops and bottlenecks |
| High bandwidth, low latency | Route selection and locality-aware scheduling | Limited by physical WAN path and relay capacity |
| Unified memory / peer memory access | Remote block/stream API | Not equivalent; remote memory access has network latency |
| Hardware-level coherence | Versioned data ownership, explicit synchronization | No transparent cache coherence across arbitrary Internet nodes |
| Hardware offload | SIMD, NIC offloads, RDMA where available | Available only on supported hardware and networks |

MFNF should expose a **logical fabric**, not pretend remote RAM is local RAM. MatrixFlow should schedule computation near data, keep intermediate state in each worker's local memory/cache, and communicate compact deltas or packed tiles.

## 7. MatrixFlow-specific opportunity

The network fabric should be designed around MatrixFlow's data representation rather than treating all work as generic byte blobs.

### 7.1 Tile and lattice transport

A message envelope should include:

- protocol version and session ID;
- job ID, task ID, source worker, destination worker;
- tensor/lattice ID and tile coordinates;
- datatype and packing mode (FP4, INT4, INT8, FP16, etc.);
- shape, stride/layout and byte length;
- sequence number, dependency/version number;
- payload checksum and optional compression/encoding metadata.

The transport layer must not reinterpret FP4 values. Packing/unpacking belongs in a tested MatrixFlow codec layer.

### 7.2 Compute near data

Prefer:
1. send compact task descriptors;
2. send only required input tiles;
3. compute locally using the worker's best supported SIMD path;
4. return partial output tiles;
5. reduce or combine at the destination.

Avoid sending entire matrices to every worker. Use a cost model that compares expected transfer time against local recomputation.

### 7.3 Heterogeneous CPU support

Workers must advertise:
- CPU vendor/model and architecture;
- logical/physical core counts where available;
- SIMD feature flags (SSE, AVX2, AVX-512, AMX, NEON, etc.);
- NUMA topology and cache sizes as reported by the guest;
- RAM and available memory;
- benchmarked memory bandwidth and compute throughput;
- network RTT, throughput, packet loss and selected path type.

The scheduler selects a safe common protocol but can dispatch different kernels to different workers. Do not assume every worker supports AVX2 or AVX-512. Each worker should execute a locally selected kernel and report its numeric contract.

## 8. Security and operational requirements

- Mutual authentication: unique per-run worker identity; short-lived credentials; no shared long-lived private key baked into repository files.
- Encrypt every path, including relay paths. Use TLS 1.3/QUIC or a WireGuard tunnel.
- Authorize workers by run ID, task lease and allowed peer list.
- Relay only authenticated sessions; enforce quotas, payload limits and timeouts.
- Do not expose an unauthenticated TCP/UDP proxy or arbitrary remote shell.
- Never put tokens or private keys in logs or artifacts.
- Expire worker membership when the GitHub Actions run ends.
- Treat worker results as untrusted until checksums and numerical validation pass.
- Apply backpressure and bounded queues; a slow worker must not exhaust relay memory.

## 9. Benchmark plan

### Phase A — Network facts, no MatrixFlow changes
Run four simultaneous GitHub workers plus one coordinator/relay. Each worker:
- registers over outbound TLS;
- keeps its connection open;
- exchanges small ping/echo messages with the coordinator;
- reports observed route, RTT distribution, jitter, loss and reconnect count.

Capture whether outbound UDP is available. Do not assume it.

### Phase B — Live relay data plane
Implement a relay pairing service. Test 1 KiB, 64 KiB, 1 MiB, 16 MiB and 64 MiB transfers:
- worker-to-coordinator;
- worker-to-worker through relay;
- concurrent transfers in both directions.

Measure throughput, p50/p95/p99 latency, CPU use, bytes relayed, retransmissions and end-to-end wall time.

### Phase C — Direct peer upgrade
Add QUIC peer connection attempts and NAT traversal. Record:
- direct connection success rate;
- time to establish;
- time to upgrade from relay to direct;
- percentage of bytes sent direct vs relayed;
- performance improvement over relay.

### Phase D — Overlay comparison
Run the same tests over:
- raw outbound TLS/TCP relay;
- WireGuard overlay where feasible;
- Tailscale direct/peer-relay/DERP paths;
- native QUIC/libp2p prototype.

This is an empirical comparison, not a presumption that one route always wins.

### Phase E — MatrixFlow workload
Use deterministic matrix/tensor tiles:
- exact input and output checksums;
- full reconstructed output compared element-by-element with a single-node reference;
- FP4 pack/unpack round-trip tests;
- variable tile sizes and communication/computation ratios;
- one, two and four workers;
- heterogeneous and homogeneous CPU cohorts.

### Phase F — Fabric scheduling
Use measured link bandwidth/latency and CPU throughput to decide:
- which worker receives each tile;
- whether to send data or recompute;
- whether to create a direct peer link;
- when to aggregate partial results;
- when to abandon a slow route or worker.

## 10. Initial acceptance criteria

The first working prototype is successful when:

1. Four separate GitHub-hosted workers simultaneously establish authenticated live sessions to one coordinator.
2. The coordinator can route a message from worker A to worker B while both jobs are still running.
3. At least one large binary payload is transferred and verified end-to-end without GitHub artifact upload/download.
4. The system records whether the path was direct or relayed.
5. A worker can disconnect and reconnect without corrupting another worker's task.
6. A complete distributed matrix result is reconstructed and compared element-by-element against a single-host reference.
7. The benchmark reports compute-only time and network-inclusive end-to-end time separately.

Do not claim an NVLink-equivalent fabric based on these tests. The claim at this stage is a secure, live, topology-aware software interconnect.

## 11. Proposed software modules

Suggested package layout, to be adapted to existing repository conventions after inspecting the codebase:

```
matrixflow/network/
  protocol.py          # versioned message envelope
  identity.py          # per-run worker identity and auth
  rendezvous.py        # registration, peer discovery, session state
  relay.py             # multiplexed stream relay
  quic_transport.py    # direct QUIC data path
  overlay_adapter.py   # WireGuard/Tailscale diagnostic adapter
  topology.py          # direct/relay graph and route state
  telemetry.py         # RTT, loss, throughput, path transitions
  scheduler.py         # network-aware task placement
  tests/
    test_protocol.py
    test_relay_pair.py
    test_reconnect.py
    test_payload_integrity.py
    test_distributed_reference.py
```

This is a proposed layout, not a claim that these files have already been implemented.

## 12. Immediate next build

Build a minimal **MFNF live relay proof-of-concept** before attempting direct peer hole punching:

- coordinator/relay listens on a public endpoint;
- all workers connect outbound and authenticate with short-lived run-scoped tokens;
- workers are paired by worker ID;
- the relay forwards framed binary messages between two live sessions;
- sender and receiver verify SHA-256 and sequence numbers;
- telemetry records throughput and latency;
- one worker sends a message to another while all four jobs remain active.

This directly answers the most important open question: can the hosted workers maintain simultaneous live sessions and exchange data in real time despite their independent network boundaries?

Once that is proven, add direct QUIC peer paths and automatic route upgrades.

---

## 13. Research references

- libp2p standalone connectivity, QUIC and hole punching: https://libp2p.io/docs/standalone-connectivity
- libp2p hole-punching concepts and relay fallback: https://docs.libp2p.io/concepts/hole-punching
- libp2p Direct Connection Upgrade through Relay specification: https://github.com/libp2p/specs/blob/master/relay/DCUtR.md
- WireGuard cryptokey routing and peer identity model: https://www.wireguard.com/papers/wireguard.pdf
- Tailscale device connectivity and direct/relay fallback: https://tailscale.com/docs/reference/device-connectivity
- Tailscale connection types and path diagnostics: https://tailscale.com/docs/reference/connection-types
- Tailscale peer relays: https://tailscale.com/docs/features/peer-relay
- OpenUCX transport abstraction (TCP, shared memory, RDMA, GPU transports): https://openucx.readthedocs.io/en/master/

## 14. Research conclusion

The practical route is a layered fabric:

**MatrixFlow scheduler + authenticated rendezvous + persistent outbound sessions + direct QUIC peer links when possible + encrypted relay fallback + network-aware tile scheduling.**

For the immediate GitHub-hosted-runner environment, start with a public relay because it avoids depending on inbound connectivity. Then add direct paths to reduce relay overhead. Keep the transport replaceable so the same MatrixFlow API can later use fast LAN TCP, shared memory, RDMA/UCX, or other hardware transports when workers are on a suitable network.

The key engineering principle is that **the fabric must adapt to the network each worker actually has**, rather than requiring all workers to share one subnet or firewall configuration.
