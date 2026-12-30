# MatrixFlow router / transport benchmark — 2026-12-30

**Workflow:** [52714956179](https://github.com/pirateal/MatrixFlow/actions/runs/52714956179)  
**Branch:** `matrixflow-router-benchmark-v1`  
**Commit:** `a3a410f0befb7da4188b26cf91b611e02166c3e2`  
**Result:** local hub benchmark and authenticated QUIC loopback passed.

## Test scope

One Ubuntu 24.04 GitHub-hosted runner, with independent worker/controller processes on the same host and loopback/veth-free local sockets. This isolates software forwarding overhead and validates bidirectional routing. It is **not** a WAN, cross-runner, or public-ingress throughput result.

All payloads were compared byte-for-byte and SHA-256 verified.

## Direct TCP loopback baseline

| Payload per stream | Concurrent streams | Aggregate throughput |
|---:|---:|---:|
| 64 KiB | 1 | 240.815 Mbit/s |
| 64 KiB | 4 | 917.265 Mbit/s |
| 1 MiB | 1 | 2,565.929 Mbit/s |
| 1 MiB | 4 | 5,547.520 Mbit/s |
| 8 MiB | 1 | 3,673.680 Mbit/s |
| 8 MiB | 4 | 9,154.076 Mbit/s |

These very high numbers are local loopback measurements, not the throughput of the runner's external network interface.

## MatrixFlow TLS + MuxTunnel hub forwarding

The test used two independent worker processes. Both initiated outbound authenticated TLS connections to one MatrixFlow FabricController. The controller routed streams from worker A to worker B and in the reverse direction using allowlisted local destinations.

| Direction | Payload per stream | Concurrent streams | Aggregate throughput |
|---|---:|---:|---:|
| A → B | 64 KiB | 1 | 11.045 Mbit/s |
| A → B | 64 KiB | 4 | 40.382 Mbit/s |
| A → B | 1 MiB | 1 | 88.196 Mbit/s |
| A → B | 1 MiB | 4 | 363.573 Mbit/s |
| A → B | 8 MiB | 1 | 431.434 Mbit/s |
| A → B | 8 MiB | 4 | 706.278 Mbit/s |
| B → A | 64 KiB | 1 | 4.170 Mbit/s |
| B → A | 64 KiB | 4 | 15.923 Mbit/s |
| B → A | 1 MiB | 1 | 49.250 Mbit/s |
| B → A | 1 MiB | 4 | 370.071 Mbit/s |
| B → A | 8 MiB | 1 | 428.556 Mbit/s |
| B → A | 8 MiB | 4 | 854.790 Mbit/s |

All 12 hub cases reported matching SHA-256 values. The controller logged both worker authentications. The existing separate integration test also passed four concurrent bidirectional streams.

Interpretation:
- The hub route works locally and supports 8 MiB per stream.
- Larger payloads and concurrency improve aggregate throughput substantially.
- Small-message latency is dominated by Python thread, stream-open, and forwarding overhead. The single-stream 64 KiB values vary by direction and should be repeated before optimization claims.
- The current controller is a stream router, not yet a high-speed general IP router. It uses Python threads and a MuxTunnel framing layer; native batching and a kernel data plane are likely needed for higher packet rates.

## QUIC loopback

- Four authenticated TLS 1.3 QUIC streams.
- 1 MiB total (256 KiB per stream).
- SHA-256 verified on both endpoints.
- Handshake: 6.645 ms.
- QUIC PING RTT p50: 1.373 ms.
- Measured stream throughput: 44.436 Mbit/s.

This is a small loopback smoke test, not a fair bulk-throughput comparison with the 8 MiB MuxTunnel test. A 512 KiB-per-stream attempt timed out in the existing QUIC transport path, so QUIC flow-control/stream handling needs investigation before it can be selected as the bulk data plane. Keep the already-tested 256 KiB stream case as the current QUIC regression baseline.

## Failed attempts and harness correction

- The initial 8 MiB TCP echo test stalled because the test server echoed data before consuming the complete request, while the client sent the whole request before reading. The test service was corrected to buffer until FIN, then echo.
- The corrected benchmark completed all direct TCP and MatrixFlow hub tests.
- The 512 KiB QUIC-per-stream experiment timed out; do not conceal this as a passing test.

## Decision

The best currently verified MatrixFlow connectivity architecture is **hub-and-spoke using the existing authenticated outbound TLS + MuxTunnel controller/router**, because it already supports reverse links, bidirectional worker-to-worker stream routing and recovery tests on hosted runners. It is the only current approach with actual multi-worker hosted connectivity evidence.

For performance improvement, compare a kernel WireGuard hub against the existing MatrixFlow Mux router, and improve QUIC flow control. Use direct peer QUIC opportunistically only after an authenticated path and real data transfer succeed. Do not make full mesh the connectivity requirement.

The local benchmark does not establish external runner throughput. A remote eight-worker test still requires a stable, reachable router/ingress endpoint. No Pinggy or Cloudflare public ingress was enabled by this benchmark.

## Next qualification

1. Run WireGuard kernel hub benchmark on the same runner using isolated network namespaces/veth and compare encrypted throughput/CPU with TLS-Mux.
2. Debug QUIC flow control and repeat matched 1 MiB / 8 MiB transfer tests.
3. Obtain approval for a stable public router endpoint or ingress, then run two-, four- and eight-runner remote hub tests.
4. Measure WAN packet-size sweep, concurrent streams, RTT percentiles, packet loss, router CPU and bidirectional saturation.
5. Add a second router and test failover before treating the hub as a reliable service.
