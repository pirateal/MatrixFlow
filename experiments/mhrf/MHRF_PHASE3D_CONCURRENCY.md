# MHRF Phase 3D: bounded-concurrency relay benchmark

## Result

The Phase 3D sender (x86-64) and receiver (ARM64) workers both completed successfully. Each worker reported `MHRF_RELAY_V4_PASS`. For every concurrency level, the workers verified 64 MiB in each direction by exact byte count and SHA-256.

Workflow: https://github.com/pirateal/MatrixFlow/actions/runs/52081517076

## Method

- Authenticated application-level HTTPS relay through the temporary Cloudflare tunnel.
- Persistent HTTPS connection per worker thread.
- 1 MiB chunks, 64 chunks per direction (64 MiB each way).
- Concurrency levels 1, 2, 4 and 8.
- Each transfer has a unique ID; receiver and sender validate payload length and SHA-256.
- Aggregate goodput counts both directions (128 MiB total) divided by round-trip wall time. Sender and receiver are independent observations of the same exchange and must not be added together.

## Measurements

| Concurrency | Sender round trip (s) | Sender aggregate (MiB/s) | Receiver round trip (s) | Receiver aggregate (MiB/s) |
|---:|---:|---:|---:|---:|
| 1 | 62.7360 | 2.040 | 63.6203 | 2.012 |
| 2 | 35.7236 | 3.583 | 35.6890 | 3.587 |
| 4 | 24.6058 | 5.202 | 24.5793 | 5.208 |
| 8 | 19.1933 | 6.669 | 19.0828 | 6.708 |

The eight-way result is approximately 3.3x the one-way-concurrency aggregate rate. Throughput was still increasing at concurrency 8; saturation has not been established.

## Interpretation and limitations

This is application-level HTTPS relay goodput, not raw TCP throughput, direct worker-to-worker TCP, RDMA, or NIC line rate. It includes Cloudflare tunnel, HTTPS, relay queueing, request/acknowledgement, serialization and worker overhead. The test uses a single 1 MiB chunk size and a bounded in-memory relay queue. The two role measurements describe the same transfers and are not additive.

The concurrency improvement indicates that overlapping requests helps hide per-request and network latency. It does not prove that the underlying network's RTT has decreased. A true latency comparison needs direct TCP connect/RTT measurements and application-level one-way/round-trip timings, collected between the same worker pair under idle and loaded conditions.

## Next engineering steps

1. Add a direct TCP worker-to-worker benchmark alongside the relay test: connect/handshake time, TCP RTT, small-message latency (e.g. 64 B, 1 KiB, 4 KiB), and bulk throughput.
2. Measure TCP socket options and congestion-control state; compare default settings with measured, conservative tuning rather than assuming larger buffers always help.
3. Benchmark persistent streams, larger chunks, bounded parallel streams and backpressure; record CPU use, retransmits, RTT, queue depth and memory.
4. Test concurrency 12 and 16 only with explicit queue/memory limits and timeouts; repeat runs to quantify variance.
5. Keep direct TCP, HTTPS relay and RDMA results in separate transport classes. A successful relay test must never be described as RDMA or direct network connectivity.
