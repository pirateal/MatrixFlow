# MHRF Phase 3 — authenticated relay data-plane qualification

## Why this phase exists

Phase 2 completed a real two-worker qualification attempt. Two workers registered locally usable Azure MANA RoCE v2 endpoints, but both direct private-path tests failed (one returned `No route to host`, one timed out). No RDMA WRITE completed and no bandwidth was measured.

The Phase 2 Cloudflare tunnel carried rendezvous metadata only. It did not carry worker payloads. All worker jobs could reach that control endpoint, which gives us a practical next experiment: an explicitly separate, authenticated application-level relay data plane.

## Goal

Prove that two independent GitHub-hosted workers can exchange bytes through an outbound HTTPS relay even when their private addresses cannot reach each other. This is a transport fallback experiment, not an RDMA test.

The relay must report a pass only after:
1. Worker A sends a bounded payload with a fresh run nonce and transfer ID.
2. The relay stores the payload under a short-lived, authenticated transfer key.
3. Worker B retrieves the exact payload through its own outbound HTTPS connection.
4. Worker B verifies byte count and SHA-256 against the sender's manifest.
5. Worker B sends a reply payload through the relay.
6. Worker A retrieves and verifies the reply.
7. Both workers report the same transfer ID and successful bidirectional verification.

## Transport classification

MHRF must keep these states separate:

| Path | What a pass proves | What it does not prove |
|---|---|---|
| Local RDMA ready | Device, provider, active port and usable GID exist locally | Peer reachability |
| Direct TCP pass | Worker-to-worker TCP path works | RDMA-CM or RDMA WRITE |
| Direct RDMA WRITE pass | Actual verbs data transfer works between the two workers | Persistent access to those VMs |
| HTTPS relay pass | Workers exchange verified payloads via an outbound relay | Direct network, RDMA, or zero-copy transfer |

The scheduler should prefer verified direct RDMA, then verified direct TCP, then authenticated relay. It must never label relay traffic as RDMA or use relay throughput as an RDMA bandwidth result.

## Relay protocol requirements

- Reuse the run-scoped secret already generated for the experiment; never reuse the GitHub token as a data-plane credential.
- Require bearer authentication on every relay operation.
- Bind each transfer to explicit sender and receiver worker IDs, a run nonce, and an expiry.
- Use random transfer IDs; reject path traversal and unknown IDs.
- Enforce a small hard payload cap initially (1 MiB), request-body length checks, and bounded in-memory storage.
- Apply TTL cleanup and a total memory cap. Reject new transfers when full rather than silently evicting an active transfer.
- Use one-shot receive/ack semantics so duplicate polls cannot cause ambiguous delivery.
- Redact private IPs, secrets, payload bytes and raw identifiers from logs.
- Do not persist payloads to the repository, workflow artifacts, or logs.
- Keep the existing metadata broker endpoints and semantics intact; expose relay operations as a distinct API surface.
- Do not put an unauthenticated public file-transfer endpoint on the tunnel.

## Test plan

### A. Unit tests
- Valid authenticated publish/read/ack round trip.
- Wrong bearer token rejected.
- Wrong receiver worker ID rejected.
- Expired transfer rejected.
- Duplicate receive/ack handled deterministically.
- Payload over cap rejected before allocation.
- Memory-cap enforcement and TTL cleanup.
- Invalid transfer IDs rejected.

### B. Cross-worker integration
- Launch one relay broker behind the existing temporary HTTPS tunnel.
- Launch independent x86-64 and ARM64 workers.
- Workers publish and receive in both directions.
- Verify SHA-256 and exact byte counts for payload sizes 64 B, 4 KiB, 64 KiB, and 1 MiB.
- Repeat transfers to measure application-level relay latency and effective throughput.
- Record worker architecture, payload size, elapsed time, effective MB/s, retry count and digest status.
- Report failures distinctly: relay unavailable, auth rejected, transfer expired, payload mismatch, timeout, capacity exceeded.

### C. Direct path remains independent
Keep the existing MANA/Mellanox direct TCP and RDMA qualification unchanged. A relay pass must not overwrite or upgrade a direct-path result.

## Phase 3 acceptance criteria

- Unit tests pass on the preflight runner.
- At least one independent x86-64/ARM64 pair completes a bidirectional payload exchange through the relay.
- Both directions verify exact byte count and SHA-256.
- The report clearly labels the result `HTTPS_RELAY_PASS`.
- The report states that the relay is a software/network fallback and not hardware RDMA.
- No secrets, payload data, or private IPs appear in public workflow logs or artifacts.

## Intended MHRF architecture

```
                 authenticated HTTPS control + relay
       +--------------------------------------------------+
       |                                                  |
  Worker A (x86)                                      Worker B (ARM)
       |                                                  |
       +-- publish payload --> Relay store <-- receive ---+
       +-- receive reply ----> Relay store <-- publish ---+

  Separate direct path (attempted independently):
  Worker A RNIC ------------------------------ Worker B RNIC
                  TCP / RoCE v2 / RDMA-CM
```

The relay is a temporary bridge for proving distributed worker communication across network boundaries. Once the data protocol is validated, MHRF can put a transport adapter above it and use the same framed packet format over direct TCP, RDMA, or relay.

## Current evidence and limits

- Phase 1 discovered 144 guest-visible worker profiles (72 x86-64, 72 ARM64).
- Phase 2 exposed local MANA RoCE v2 readiness on a small subset of allocations.
- In the latest completed Phase 2 run, two MANA-ready servers registered and two MANA-ready clients reached them, but the direct TCP probes failed (one no-route, one timeout). No RDMA write succeeded.
- The workers could reach the temporary HTTPS control tunnel to register and report. That is not yet proof that a payload relay works; Phase 3 must perform and hash-check actual data exchange.
- GitHub-hosted workers remain ephemeral. Any pass proves only the tested pair and run.

