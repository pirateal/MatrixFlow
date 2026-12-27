# MHRF Phase 3B — sustained binary relay qualification

**Workflow:** [52080580693](https://github.com/pirateal/MatrixFlow/actions/runs/52080580693)  
**Branch:** `mhrf/phase3-relay-v2`  
**Commit:** `1a7aecd96eafe86b581a5d98aa5285305183375f`

## Result

Both independent workers completed successfully:

- x86-64 sender: `MHRF_RELAY_V2_PASS role=sender`
- ARM64 receiver: `MHRF_RELAY_V2_PASS role=receiver`
- DNS and HTTPS health checks passed on both workers.
- Every tested transfer had exact content verification and SHA-256 verification.
- The 1, 4, 16 and 64 MiB tests completed in both directions.

The relay-hub job remains in its deliberate 900-second keepalive step after both worker jobs have completed. Therefore the data-plane qualification is complete, while the enclosing workflow may remain in progress until hub cleanup.

## Measured throughput

Each row is a bidirectional round trip with the listed payload size sent in each direction. Effective throughput counts both directions' bytes divided by round-trip time. Sender and receiver are independent measurements of the same exchange; do not add their rates.

| Payload each direction | Chunks (4 MiB) | Sender seconds | Sender MiB/s aggregate | Receiver seconds | Receiver MiB/s aggregate |
|---:|---:|---:|---:|---:|---:|
| 1 MiB | 1 | 1.9219 | 1.041 | 2.2202 | 0.901 |
| 4 MiB | 1 | 2.1847 | 3.662 | 1.9367 | 4.131 |
| 16 MiB | 4 | 10.2335 | 3.127 | 10.3804 | 3.083 |
| 64 MiB | 16 | 34.5606 | 3.704 | 34.5807 | 3.701 |

At 64 MiB each way, the measured aggregate application-level rate was approximately 3.70 MiB/s, equivalent to about 1.85 MiB/s per direction when divided evenly. This is a relay-path measurement, not the raw NIC line rate.

## v2 implementation

- Raw `application/octet-stream` payloads; no hex expansion.
- SHA-256 digest and byte count checked at publish and receive.
- Condition-variable long polling wakes receivers on publication.
- 4 MiB maximum chunk and 16 MiB in-memory queue limit.
- Authenticated publish, receive and acknowledgement operations.
- Expiring in-memory entries and duplicate-transfer protection.
- 4 MiB chunks bound the memory requirement while allowing the 64 MiB test to run as 16 sequential chunks.

## Interpretation and limits

This proves that two independent GitHub-hosted workers, one x86-64 and one ARM64, exchanged and verified the tested payloads through the authenticated HTTPS relay.

It does **not** prove direct private TCP reachability, RDMA-CM connectivity, RoCE/MANA or Mellanox data transfer, physical host co-location, or RDMA bandwidth. The Cloudflare HTTPS tunnel and relay are application-level fallback transport. Keep those results separate from Phase 2 direct RDMA qualification.

The test is sequential per chunk, not a parallel multi-stream saturation benchmark. The observed rate includes relay, HTTPS, tunnel, request/acknowledgement and worker overhead. The 1 MiB result shows that fixed per-chunk request latency is material; larger transfers amortize that cost.

## Next engineering steps

1. Preserve this working v2 relay as the verified fallback.
2. Add a sustained multi-chunk stream benchmark with separately measured upload, download and round-trip stages.
3. Test concurrency and queue pressure before raising the 16 MiB in-memory cap.
4. Continue direct TCP private-path qualification independently.
5. Retry RDMA WRITE only on pairs with verified private-path reachability and a usable provider/GID; a relay pass is not an RDMA pass.
