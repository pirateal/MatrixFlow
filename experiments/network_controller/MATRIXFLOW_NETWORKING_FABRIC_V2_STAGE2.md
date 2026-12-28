# MatrixFlow Networking Fabric v2 — Stage 2 Engineering Plan

**Branch:** `matrixflow-network-fabric-v2`  
**Base:** `cache-aware-matrixflow-lab`  
**Date:** 2026-12-29  
**Status:** Architecture and implementation plan; no Stage 2 capability is claimed complete by this document.

## Objective

Evolve the validated MatrixFlow Network Reverse Controller and MVTCP prototype into a resilient networking fabric while preserving the existing outbound-only reverse-controller relay as the mandatory compatibility path.

The fabric must support:

- Persistent authenticated outbound node sessions.
- Automatic reconnect with bounded exponential backoff and jitter.
- Authenticated node discovery and presence leases.
- Explicit route registration, validation, expiry and withdrawal.
- Durable message queues and idempotent delivery across process restarts.
- Controller endpoint failover without changing node identity.
- Optional direct peer transport when both endpoints can prove a secure, usable path.
- Relay fallback whenever direct connectivity is unavailable or unhealthy.

This is a staged engineering target, not a claim that these capabilities are already implemented.

## Existing verified foundation

The design builds on these existing project results:

1. MFC1 authenticated identity-routed binary messaging and the eight-worker bidirectional logical mesh.
2. MVTCP Linux TUN overlay with real IPv4 UDP/TCP, concurrent TCP streams, controlled loss recovery and same-flow reordering tests.
3. HTTP/1.1 connection reuse and bounded retry behaviour in the existing agent.
4. Four-runner Slurm execution over the MatrixFlow overlay with matching checksums.
5. Six-runner x86-64/ARM64 hardware discovery.

These results validate the current prototype paths. They do not prove persistent WebSocket/QUIC sessions, durable message queues, controller HA, or direct peer connectivity.

## Architecture

Separate the fabric into four planes:

### 1. Identity and control plane

Responsibilities:

- Authenticate each node from a cryptographically verified credential.
- Bind the credential to a stable MatrixFlow node identity and authorization policy.
- Issue short-lived session IDs and lease expirations.
- Maintain node presence, advertised capabilities and endpoint candidates.
- Authorize route advertisements and route withdrawals.
- Publish controller endpoints and protocol capability negotiation.

Identity must never be inferred from a claimed sender field in a message. The authenticated session identity is authoritative.

### 2. Persistent session plane

Primary target: an outbound, mutually authenticated TLS WebSocket session from each node to a controller endpoint.

Session requirements:

- TLS certificate and hostname verification.
- Application identity authentication during session establishment.
- Version/capability negotiation.
- Heartbeat and lease renewal.
- Bounded frame sizes and per-node flow control.
- Explicit close/reason codes.
- Reconnect with exponential backoff, jitter and a maximum retry interval.
- Session resumption must re-authenticate identity; do not treat an old session ID as a credential.

Compatibility path: retain the current HTTPS request/response and HTTP keep-alive agent. If the persistent stream cannot be established, the node falls back to the proven reverse-controller HTTP relay. Do not remove long-poll/HTTP fallback until equivalent tests pass.

QUIC is a later transport option, not a prerequisite for the first persistent-session milestone. It may ultimately provide better datagram handling and direct-path support.

### 3. Routing and data plane

Maintain a logical route table keyed by destination node identity and, for MVTCP, authorized virtual prefixes.

A route record should include:

- Destination node ID.
- Route type: node identity or IP prefix.
- Prefix/address family where applicable.
- Originating authenticated node.
- Next-hop session or peer candidate.
- Transport mode: direct or relay.
- Priority/metric.
- Lease expiry.
- Route generation/version.
- Authorization/policy reference.

Rules:

- Default deny.
- Only authorized nodes may advertise configured identities or prefixes.
- Reject overlapping or unauthorized prefixes.
- Bind each virtual source address to its registered node/prefix.
- Reject source-address spoofing.
- Withdraw routes on explicit disconnect and expire them when leases lapse.
- Never expose a site's LAN or internet egress by default.

The existing reverse controller remains the relay next hop and fallback for all destinations.

### 4. Durable delivery plane

Replace volatile in-memory recipient queues with a transactional durable store.

Initial implementation target: SQLite in WAL mode for a single-controller deployment and deterministic CI tests.

Persist at minimum:

- Accepted message ID and authenticated sender.
- Recipient and per-recipient sequence.
- Exact binary frame/payload.
- Content type, payload length and digest.
- Queue state and timestamps.
- Delivery lease / in-flight owner.
- Attempt count and next eligible retry.
- Acknowledgement timestamp.
- Expiry/dead-letter status.

Acceptance semantics remain **at least once**. A message is not removed until a valid recipient ACK is committed. Consumers must remain idempotent by message ID. Do not claim exactly-once execution.

Use transactions to atomically deduplicate a sender/message ID, assign a recipient sequence and enqueue the payload. A crash between delivery and ACK may cause redelivery; this is expected and tested.

Bound queue depth, total bytes, per-node quotas and message TTL. Apply backpressure rather than silently dropping accepted work. Provide explicit expired/dead-letter reporting.

SQLite is not a multi-controller shared database. Multi-controller HA must use a shared transactional backend or a carefully designed replicated log; do not run independent SQLite files and claim failover-safe durable queues.

## Controller failover model

Implement in increasing complexity:

1. **Agent endpoint list:** nodes know a prioritized list of authenticated controller URLs for their MatrixFlow fabric.
2. **Health and failover:** on session loss, reconnect to the next endpoint with backoff; validate TLS and authenticate again.
3. **Stable cluster identity:** every controller advertises the same configured fabric/cluster ID and compatible protocol versions.
4. **Shared durable state:** before active-active or transparent controller failover is claimed, controllers must use a shared transactional queue and consistent node/route lease state.
5. **Failover test:** kill the active controller during queued-but-unacknowledged delivery; reconnect through a second controller; verify message survives, is redelivered, deduplicated and ACKed.

Until shared state is implemented, endpoint failover only restores connectivity for new sessions; it does not promise queued-message continuity across independent controllers.

## Direct peer transport with relay fallback

Direct peer connectivity is optional and opportunistic.

Candidate progression:

1. Exchange authenticated endpoint candidates through the control plane.
2. Attempt a bounded UDP connectivity check / QUIC path validation.
3. Authenticate the peer identity end-to-end and bind it to the expected node ID.
4. Promote the direct path only after challenge-response and bidirectional data-integrity checks.
5. Keep the relay path available as a fallback.
6. If direct traffic stalls, fails validation, or violates policy, revert to relay without changing the logical destination identity.

Do not assume GitHub-hosted runners permit inbound UDP or successful NAT traversal. Their outbound-only relay remains the baseline. Do not introduce an unauthenticated generic UDP forwarder, arbitrary port proxy, or unrestricted LAN route.

Direct-path encryption must be end-to-end between agents. Controller-issued candidate information is untrusted until peer authentication and path validation complete.

## Protocol evolution

Keep MFC1 message framing and identity semantics stable. Add a separately versioned session-control envelope for:

- HELLO / AUTH result.
- SESSION_READY.
- HEARTBEAT / HEARTBEAT_ACK.
- NODE_REGISTER / NODE_UPDATE.
- ROUTE_ADVERTISE / ROUTE_WITHDRAW.
- PEER_CANDIDATES.
- PATH_PROBE / PATH_VALIDATED.
- DELIVERY / DELIVERY_ACK.
- FLOW_CONTROL.
- GOAWAY / SESSION_CLOSE.

Every frame must have explicit length bounds, protocol version, message/session correlation and strict validation. Unknown mandatory frame types fail closed; optional capability extensions may be ignored only when negotiated.

Do not overload the existing MFC1 binary message envelope with routing-control semantics. Preserve backward compatibility for existing send/poll/ACK clients.

## Implementation milestones and acceptance gates

### NF2-A — Persistent authenticated sessions

- Add a separate session transport module; do not destabilize the existing HTTP agent.
- Implement outbound TLS WebSocket sessions and server-side identity binding.
- Add negotiated protocol version and heartbeat.
- Add reconnect with jitter and stale-session fencing.
- Add a compatibility test proving HTTP fallback still works.

**Pass criteria:** two independent runners establish authenticated persistent sessions; exchange bidirectional binary frames; survive a forced socket close; reconnect and continue with the same stable node IDs; reject invalid identity and stale session frames.

### NF2-B — Discovery and route registration

- Add node registry with lease-based presence.
- Add capability registration (architecture, CPU count, memory/cache metadata as reported, transport capabilities).
- Add explicit node and prefix route advertisements.
- Add route ACL, overlap checks, anti-spoofing and withdrawal/expiry.

**Pass criteria:** three nodes discover one another through the controller; authorized route is installed; unauthorized and overlapping routes are rejected; stale node route expires; existing relay messaging remains operational.

### NF2-C — Durable mailboxes

- Add SQLite WAL-backed queue implementation behind a queue interface.
- Make send deduplication, sequence assignment and enqueue one transaction.
- Persist delivery/ACK state and bounded retry metadata.
- Add queue quotas, TTL, restart recovery and dead-letter reporting.

**Pass criteria:** enqueue binary data, terminate controller before ACK, restart controller, redeliver exact bytes, verify SHA-256, ACK, and prove no further delivery; duplicate send does not create a second queue item.

### NF2-D — Controller endpoint failover

- Add ordered controller endpoint configuration.
- Add endpoint health and failover.
- Re-authenticate on each endpoint.
- Add stable fabric ID and protocol compatibility check.
- Test failover first for session restoration, then for durable delivery after shared storage exists.

**Pass criteria:** stop controller A; agent reconnects to controller B; node identity and route registration recover. Durable queued messages survive only when both controllers share the same durable backend.

### NF2-E — Direct peer path and automatic relay fallback

- Add candidate exchange and bounded UDP/QUIC path probes.
- Authenticate peers independently of controller routing.
- Add direct/relay path state machine and metrics.
- Exercise direct path on a controlled network that supports it.
- Exercise relay fallback on GitHub-hosted runners and deliberately blocked UDP.

**Pass criteria:** controlled direct path transfers authenticated binary data with matching hashes; blocked/unavailable direct path uses the reverse relay automatically; path failure returns to relay without message loss or identity change.

## Required observability

Every run should report:

- Node ID, controller ID and session ID (never credentials).
- Authentication method and negotiated protocol version.
- Connect, authenticate, heartbeat and reconnect timings.
- Current route and selected path (direct/relay).
- Queue depth/bytes, oldest message age and retry count.
- Delivered/ACKed/expired/dead-letter counts.
- Payload bytes and SHA-256 result.
- CPU, memory and network counters where available.

Keep compute time, transport time, queue wait and scheduler overhead as separate measurements.

## Security requirements

- TLS certificate and hostname validation; no insecure verification bypass.
- Short-lived credentials, scoped audience, revocation and rotation.
- Stable node identity bound to authenticated claims or provisioned keys.
- End-to-end peer authentication and encryption for direct transport.
- Replay protection and stale-session fencing.
- Default-deny node and prefix ACLs.
- Bounded frames, quotas, rate limits, queue TTL and backpressure.
- No remote shell, arbitrary proxy, or unrestricted port forwarding.
- No secrets, private keys, OIDC tokens or live tunnel URLs in source or logs.

## Recommended first coding slice

Start with **NF2-C's queue interface and SQLite implementation** only after reviewing the existing durable compute-task queue so message semantics can reuse proven transaction patterns without conflating compute-task leases with MFC1 mailbox delivery. In parallel, build NF2-A as a separate transport module using the current agent/controller contracts.

Do not combine all five capabilities in one large workflow. Keep the first CI cohort to two runners, short timeouts and small binary payloads; expand to four and then eight only after each gate passes.

## Source documents

- [MatrixFlow Network Reverse Controller](MATRIXFLOW_NETWORK_REVERSE_CONTROLLER.md)
- [MatrixFlow Virtual TCP/IP Controller](MATRIXFLOW_VIRTUAL_TCPIP_CONTROLLER.md)
- [MVTCP test log](MATRIXFLOW_MVTCP_TEST_LOG.md)
- [Durable compute task API](DURABLE_COMPUTE_TASK_API.md)
- [Network controller README](README.md)
