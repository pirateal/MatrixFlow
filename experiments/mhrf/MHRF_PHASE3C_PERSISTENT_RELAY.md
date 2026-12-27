# MHRF Phase 3C — Persistent HTTPS Relay Results

**Status: bidirectional payload qualification passed.**

- Workflow: [#52081129600](https://github.com/pirateal/MatrixFlow/actions/runs/52081129600)
- Branch: `mhrf/phase3-relay-v3`
- Commit: `ea1711911114b44d661a34101801630fac836300`
- Pair: x86-64 sender and ARM64 receiver
- Protocol: authenticated HTTPS through a Cloudflare quick tunnel to the relay hub
- Integrity: both workers reported `MHRF_RELAY_V3_PASS`; exact payload bytes and SHA-256 verified at each size.

## Results

Payload size is per direction. Aggregate effective throughput counts both directions' bytes divided by the measured round-trip time. Sender and receiver are independent measurements of the same exchange; do not add their rates.

| Payload each direction | Chunks | Sender round trip | Sender aggregate | Receiver round trip | Receiver aggregate |
|---:|---:|---:|---:|---:|---:|
| 1 MiB | 1 | 1.0472 s | 1.910 MiB/s | 0.4908 s | 4.075 MiB/s |
| 4 MiB | 1 | 1.1756 s | 6.805 MiB/s | 1.2212 s | 6.551 MiB/s |
| 16 MiB | 4 | 4.8444 s | 6.606 MiB/s | 4.8870 s | 6.548 MiB/s |
| 64 MiB | 16 | 20.5171 s | 6.239 MiB/s | 20.4443 s | 6.261 MiB/s |

At 64 MiB each way, the measured aggregate application-level rate was approximately **6.24–6.26 MiB/s**. Dividing evenly between directions gives roughly 3.12 MiB/s per direction, but actual directional measurements are asymmetric.

### Directional timings at 64 MiB

| Worker | Upload to relay | Upload rate | Download from relay | Download rate |
|---|---:|---:|---:|---:|
| x86-64 sender | 2.9490 s | 21.703 MiB/s | 9.7802 s | 6.544 MiB/s |
| ARM64 receiver | 2.7774 s | 23.043 MiB/s | 2.8096 s | 22.779 MiB/s |

The sender's reply download was the slowest measured leg in this run. The different per-worker measurements and relay/tunnel path mean these numbers are not raw NIC throughput.

## Change from Phase 3B

Phase 3B's 64 MiB each-way baseline was approximately 3.70 MiB/s aggregate. Phase 3C measured approximately 6.24 MiB/s, around **1.69×** that earlier result in this run.

Phase 3C reuses one `HTTPSConnection` object per worker and enables HTTP/1.1 keep-alive responses on the relay server. It also records upload and download timing separately. The improvement is consistent with reducing repeated connection setup overhead, but this is a single comparison run; repeat runs are needed to establish a stable gain.

## Integrity and scope

- 1, 4, 16 and 64 MiB payloads completed in both directions.
- The 64 MiB case used sixteen sequential 4 MiB chunks per direction.
- Both workers reported SHA-256 verification and their role-specific PASS marker.
- This is an authenticated application-level HTTPS relay via a hub and Cloudflare tunnel.
- It is **not** direct worker-to-worker TCP, RDMA/RoCE, or a measurement of physical NIC line rate.
- It does not prove physical host co-location or exclusive hardware resources.

## Next steps

1. Repeat the benchmark to quantify run-to-run variance.
2. Add controlled concurrency levels (1, 2, 4, 8) with bounded queues and full-stream hashes.
3. Investigate the sender-side reply-download asymmetry.
4. Continue direct private TCP and RDMA qualification as separate transport tracks.
