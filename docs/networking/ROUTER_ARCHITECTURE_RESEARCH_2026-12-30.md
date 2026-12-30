# MatrixFlow internal router architecture research

**Date:** 2026-12-30  
**Branch:** `matrixflow-router-benchmark-v1`  
**Status:** research and local benchmark in progress; no new remote-router qualification is claimed.

## Executive recommendation

Build a MatrixFlow-managed hub-and-spoke network controller with a separate forwarding data plane. Workers maintain persistent outbound authenticated sessions to a reachable router. The controller owns node identity, policy, route registration, health, generations and failover; the router forwards data and does not perform scheduling or expensive control-plane work on every packet.

Use adaptive path selection:

1. Attempt direct peer transport when a candidate pair has completed authenticated connectivity checks.
2. Keep the hub route available while a direct path is tested.
3. Select direct QUIC/WireGuard only after a real data exchange succeeds.
4. Fall back to the hub immediately when the direct path fails.
5. Use a second router/relay for recovery and promotion.

Do not require a full mesh. For eight nodes, full mesh means 56 directed relationships; a hub design needs one persistent worker-to-router session per node and controller-managed forwarding.

## Evidence from MatrixFlow

### Direct UDP / QUIC

- Two-runner direct UDP qualification passed for one x86-64 and one ARM64 runner: 100 probes each, 0% loss, approximately 37.8 ms RTT.
- A direct QUIC pair test passed over that already-punched UDP socket: four bidirectional streams, 1 MiB total, SHA-256 exact, approximately 65.7 ms p50 ping RTT and 9.36 Mbit/s in the smoke test.
- The later eight-runner same-architecture direct UDP attempt failed: rendezvous succeeded but no authenticated peer probes or acknowledgements were received.
- Therefore, direct UDP/QUIC remains an opportunistic optimization, not the default connectivity guarantee.

### Existing MatrixFlow hub/router code

`tcp_mux_fabric.py` already implements the basic reverse-link hub model:
- Each worker creates an outbound TLS session to the controller.
- Workers authenticate using a challenge-response HMAC.
- The controller holds a session registry and applies source/target/destination allowlists.
- The controller routes a requested stream over the target worker's existing reverse link.
- Each worker only connects to its explicitly allowlisted local IP/port services.
- The `MuxTunnel` multiplexes concurrent streams and uses binary DATA frames.

The existing TUN overlay also implements packet routing at the controller, but its registry is currently fixed to four worker identities and its hosted deployment depends on public ingress. It must be generalized before an eight-node primary/standby fabric can be claimed.

### Important measured limitation

The distributed FP4 108-case hosted run passed exactness but the best four-worker full-path case was still slower than the matched one-worker path. Routing and scheduling overhead must be measured independently from compute time before expecting distributed speedup.

## External architecture comparison

### WireGuard hub-and-spoke

WireGuard is a strong candidate for the encrypted packet data plane. It is small, uses UDP, and has a kernel implementation. MatrixFlow should manage peer keys, allowed-address assignments, route policy, health and failover rather than reimplement cryptography.

A central WireGuard router can guarantee a path when all workers can reach its stable public UDP endpoint. It does not guarantee a particular throughput: router NIC capacity, CPU, location, packet size, MTU and kernel processing become the shared bottleneck.

Reference: https://www.wireguard.com/

### QUIC relay / native MatrixFlow QUIC router

QUIC offers authenticated streams and, with RFC 9221, unreliable datagrams on the same connection and security context. Datagrams are congestion controlled, but cannot be fragmented and have no built-in flow control. They suit small latency-sensitive messages; reliable streams suit bulk data and task results.

Reference: https://www.rfc-editor.org/rfc/rfc9221.html

A MatrixFlow QUIC hub can multiplex worker connections and forward authenticated logical channels. It should initially use a mature QUIC implementation, not a home-grown QUIC protocol.

### Nebula

Nebula provides an encrypted layer-3 overlay, lighthouse-assisted discovery, NAT traversal and relay fallback. Its documentation is explicit that relay hosts need a publicly reachable IP and inbound UDP access. It has no TCP fallback when UDP is blocked.

References:
- https://nebula.defined.net/docs/
- https://nebula.defined.net/docs/config/relay/
- https://nebula.defined.net/docs/guides/nat-traversal/

Nebula is a useful reference implementation and possible comparison candidate, but its public relay requirement does not disappear on GitHub-hosted runners.

### NetBird

NetBird combines WireGuard, ICE/STUN connectivity checks and relay fallback. Its relay supports QUIC and WebSocket fallback, and self-hosted relay instances can be placed close to workers. This is a useful reference for the desired adaptive architecture.

References:
- https://docs.netbird.io/about-netbird/understanding-nat-and-connectivity
- https://docs.netbird.io/about-netbird/how-netbird-works
- https://docs.netbird.io/selfhosted/maintenance/scaling/scaling-your-self-hosted-deployment

MatrixFlow should borrow the architectural pattern, not depend on a third-party control plane.

### AF_XDP / XDP

These are later optimization options for a router with a suitable Linux kernel and network interface. AF_XDP supports high-performance packet processing through UMEM and RX/TX rings. It is not the first implementation target for GitHub-hosted VMs, where NIC/driver capabilities are not controlled.

Reference: https://docs.kernel.org/networking/af_xdp.html

## Recommended MatrixFlow design

### Control plane

- Durable node identity and run/epoch-scoped credentials.
- Node registration, heartbeat and inventory.
- Dynamic overlay address allocation.
- Route registration and source-spoof prevention.
- Primary/standby router election.
- Route-generation fencing to reject stale sessions.
- Durable task queue and idempotent task IDs.
- Metrics for RTT, loss, throughput, queue depth, CPU and reconnect count.

### Data plane

Start with two measured options:

1. **WireGuard kernel hub** for general IP traffic and proven encrypted packet forwarding.
2. **MatrixFlow QUIC hub** for multiplexed application streams and latency-sensitive datagrams.

Keep the existing TLS/Mux reverse-link fabric as a compatibility fallback while the new data plane is qualified. Avoid stacking redundant encryption without a threat-model reason. If the hub terminates encryption, document that the hub can observe plaintext; use pairwise end-to-end encryption when that is not acceptable.

### Router placement

A GitHub-hosted runner is ephemeral and normally cannot accept unsolicited inbound connections. Naming one of the acquired high-cache runners as the router does not make it publicly reachable.

For a reliable remote fabric, one stable public endpoint is required: either a dedicated router with public UDP/TCP reachability, or an approved ingress/relay to which the router maintains an outbound connection. A public relay is a real data-path hop and its bandwidth and geographic placement matter.

A single router is a single point of failure. The desired production-like arrangement is primary router plus warm standby router, with workers able to reconnect to the standby and restore routes.

## Current test being added

`router_benchmark.py` and `.github/workflows/matrixflow-router-benchmark.yml` compare on a single GitHub runner:

- Direct TCP loopback baseline.
- MatrixFlow TLS + MuxTunnel hub forwarding between two independent worker processes.
- Authenticated QUIC loopback with four parallel streams.

This isolates protocol and controller forwarding overhead. It is explicitly **not** a WAN throughput result and cannot establish inter-runner connectivity.

## Qualification gates before choosing a production path

1. Local hub benchmark completes with checksums and throughput recorded.
2. Remote two-worker hub test with a stable reachable router endpoint.
3. Four-worker then eight-worker hub test with bidirectional transfers and all directed route checks.
4. Packet-size sweep, concurrency sweep, p50/p95/p99 RTT, loss and router CPU.
5. Worker reconnect and router process failure.
6. Primary-router failure and standby promotion.
7. Distributed FP4 workload with network time, queue time and compute time separated.

Do not claim a networked 4+4 primary/standby pool until gates 2–6 pass on the actual eight acquired machines.

## Benchmark update — WireGuard central hub now passes locally

The follow-up hosted test [52715524096](https://github.com/pirateal/MatrixFlow/actions/runs/52715524096) created a three-namespace topology: one WireGuard router and two worker peers. Worker-to-worker traffic was routed through the router, not sent directly.

- 5/5 pings succeeded; 0% packet loss.
- Overlay RTT: 0.337 ms average on the same-host veth topology.
- Four-stream iperf3 throughput: 2,084.816 Mbit/s A→B and 2,055.672 Mbit/s B→A.
- The Linux kernel WireGuard interface and routed central-hub path both passed.

This is the strongest local data-plane result so far. It does not represent WAN performance. The MatrixFlow TLS/Mux loopback echo benchmark reached approximately 706–855 Mbit/s for 8 MiB × 4 streams, but it uses a different transfer pattern; do not quote the two figures as a precise speedup comparison.

**Updated recommendation:** implement MatrixFlow's controller around a WireGuard kernel hub as the primary IP data plane. Retain the TLS/Mux reverse-link fabric as a fallback. QUIC remains an application transport candidate until the current 512 KiB-per-stream timeout is resolved and larger transfers are qualified.

The test still configures WireGuard peers directly through `wg`; the MatrixFlow-managed WireGuard controller, remote public-endpoint deployment, and eight-runner failover are not yet implemented or qualified.
