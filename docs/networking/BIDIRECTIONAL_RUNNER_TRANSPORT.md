# MatrixFlow Bidirectional Runner Networking and Transport Security

**Status:** Engineering baseline / security requirements  
**Branch:** `matrixflow-bidirectional-secure-transport-v1`  
**Date:** 2026-12-29  
**Scope:** Ephemeral GitHub Actions runners communicating as MatrixFlow workers.

## 1. Purpose

Provide a reliable, observable, authenticated, encrypted, and genuinely bidirectional communication fabric between independent GitHub-hosted runners. This document is the reference point for networking experiments, failure diagnosis, security review, and future MHRF/MVTCP integration.

A passing job must never be described merely as "networking works". It must state which transport, direction, peer identity, payload size, integrity check, and failure conditions were actually tested.

## 2. Current evidence and limits

The following are prior experiment results recorded in project work and must be kept distinct:

- Four-worker Chisel bridge: all four workers connected in the reported run.
- Three 2 MiB transfers were SHA-256 verified; reported rates were 4.08, 7.06, and 4.83 MiB/s.
- Artifact relay demonstrated an A-to-B-to-A exchange, but is storage-mediated rather than a live network data plane.
- Direct inbound TCP between ordinary hosted runners previously timed out. This is consistent with runner isolation, NAT, or firewall policy; it is not proof of a single specific cause.
- A compact MVTCP probe was added at `experiments/network_controller/mvtcp_bidir_probe.py`. It exercises four TCP streams and UDP echo/latency over the overlay and verifies returned payloads.
- The MVTCP probe is currently a connectivity/integrity diagnostic, **not a secure transport protocol**. It has no peer authentication, message authentication, encryption, or replay protection. Do not expose its listeners to an untrusted network.
- Slurm over the IPv4 TUN overlay has been prototyped. Slurm success does not by itself prove secure peer identity or bidirectional application data-plane correctness.

These are historical results, not a claim that a fresh run is currently passing.

## 3. Define directionality precisely

For workers A and B, test and report these separately:

1. **A initiates to B:** A opens a connection to B; B receives and authenticates A; B returns a response over that connection.
2. **B initiates to A:** B independently opens a connection to A; A receives and authenticates B; A returns a response.
3. **Full duplex:** Both sides send application data concurrently on the same established session.
4. **Reverse reconnect:** After a controlled disconnect, both peers can re-establish the required paths without stale routes or stale identity.
5. **Multi-peer:** Repeat the above for each required pair in the worker set; do not infer four-worker mesh connectivity from one successful pair.

A TCP response on an A-originated connection proves bidirectional bytes on that established connection. It does **not** prove B can initiate a new connection to A. Record those as different test outcomes.

## 4. Network architecture

Use a layered transport design:

- **Control plane:** GitHub Actions job outputs, workflow artifacts, and GitHub APIs may coordinate worker discovery, run metadata, and small bootstrap records. They are not the live data plane.
- **Preferred data plane:** Private overlay addresses and authenticated encrypted peer tunnels where the runner environment permits them.
- **Reachability fallback:** An outbound-established authenticated relay/reverse tunnel when inbound runner-to-runner connections are blocked. Both endpoints must authenticate; the relay must not become an unauthenticated open proxy.
- **Direct path:** Use direct TCP/UDP only after the exact runner pair and port have passed reachability tests. Do not assume advertised addresses or same-workflow placement imply reachability.
- **Transport abstraction:** Keep the worker message protocol independent of whether bytes travel directly, through a tunnel, or through a relay. Record the selected path for every session.

Prefer GitHub-native coordination and runner networking where possible. Do not make Cloudflare a required dependency.

## 5. Security requirements (must-pass)

### 5.1 Worker identity and admission

- Assign every worker a unique run-scoped identity: repository, workflow run, job, worker ID, and a fresh session identifier.
- Authenticate both ends before admitting application data.
- Bind credentials to the specific repository/workflow/run and intended peer set; reject credentials from another run.
- Prefer short-lived credentials issued by a broker that validates GitHub OIDC claims. The broker must validate issuer, audience, repository, workflow/ref, run identity, and expiry before issuing a narrowly scoped worker credential.
- If OIDC brokerage is not available in an experiment, use a short-lived, high-entropy per-run secret delivered through a protected channel. Never commit it or put it in artifacts, workflow outputs, command-line arguments, or logs.
- Do not use a long-lived personal access token as a worker-to-worker transport credential.

### 5.2 Encryption and message integrity

- Encrypt data in transit using a reviewed authenticated transport (for example, TLS 1.3/mTLS or a properly configured WireGuard-based overlay).
- Authenticate the peer, not merely the tunnel server.
- Every application message must be integrity-protected. If the transport already provides authenticated encryption, do not invent a second cryptographic protocol; use a versioned message envelope for framing and validation.
- If a message-level MAC is required across an untrusted relay, use a standard HMAC construction with a per-run key and constant-time verification. Never use a plain checksum or SHA-256 digest as sender authentication.
- Keep SHA-256 payload hashes for transfer-integrity diagnostics, not as a replacement for authentication or encryption.

### 5.3 Replay, routing, and access control

- Include protocol version, run/session ID, sender worker ID, recipient worker ID, message ID/sequence, message type, and payload length in the envelope.
- Reject wrong-run messages, wrong-recipient messages, duplicate/replayed sequence numbers, expired sessions, malformed lengths, and unknown protocol versions.
- Apply bounded message sizes, connection counts, timeouts, and rate limits.
- Bind listeners to the private overlay interface, not all interfaces, unless a test explicitly requires otherwise.
- Permit only required peer-to-peer ports. Never create a public unauthenticated TCP or UDP echo service.
- Do not forward arbitrary traffic or provide unrestricted SOCKS/proxy access through worker tunnels.
- Fail closed when authentication, peer membership, route selection, or key refresh fails.

### 5.4 Secrets and GitHub Actions

- Set workflow token permissions explicitly and minimally per job.
- Use `id-token: write` only in the job that needs OIDC issuance; use `contents: read` for checkout where possible.
- Pin third-party actions to reviewed full commit SHAs.
- Never print tokens, private keys, tunnel credentials, OIDC assertions, or secret-bearing environment variables.
- Do not upload secrets or raw credential-bearing configs as artifacts. Treat artifacts as readable by anyone with sufficient repository/workflow access.
- Avoid putting secrets in process arguments because they may be visible in process listings and logs.
- Ensure cleanup removes temporary key files, tunnel configs, sockets, and credentials even after job failure.

## 6. Standard worker message envelope

Use a versioned, length-bounded envelope above the authenticated transport. Suggested logical fields:

| Field | Purpose |
|---|---|
| `version` | Protocol compatibility |
| `run_id` / `session_id` | Isolate workflows and sessions |
| `sender_id` / `recipient_id` | Bind message to worker identities |
| `message_id` / `sequence` | Deduplication and replay rejection |
| `message_type` | Data, acknowledgement, heartbeat, control, shutdown |
| `payload_length` | Enforce bounded framing |
| `payload` | Application data |

The envelope is a protocol contract, not a cryptographic design. Authentication and confidentiality come from the reviewed secure transport or standard cryptographic library.

For reliable delivery, define acknowledgement semantics, retry limits, idempotency rules, and bounded queues. A retry must not execute a non-idempotent task twice.

## 7. Required staged validation

Keep experiments small and quick. Start with two workers; expand to four only after the two-worker gate passes.

### Stage 0 — Inventory and route discovery

Record runner OS/kernel, interface addresses, routes, DNS, listener bind address, port availability, and whether the peer address is directly reachable. Redact public IPs and all secrets from published logs.

### Stage 1 — Two-worker authenticated session

- Start B's listener on the private overlay interface.
- A connects to B and completes peer authentication.
- Send a small nonce-bearing request; validate the response.
- Repeat with B initiating a new connection to A.
- Fail the job if either direction is missing.

### Stage 2 — Full-duplex and integrity

- Simultaneously transmit in both directions.
- Use deterministic payloads and verify SHA-256 after transfer.
- Test a small payload first, then 64 KiB, 256 KiB, and 2 MiB.
- Report bytes per direction separately, aggregate throughput, latency median/p95, loss, retransmits where observable, and transfer duration.

### Stage 3 — Negative security tests

All of these must be rejected:

- Missing credential.
- Invalid credential.
- Credential from another workflow run.
- Wrong peer identity or recipient.
- Expired session.
- Replayed message ID/sequence.
- Truncated or oversized frame.
- Unknown protocol version.
- Unauthenticated UDP datagram.
- Relay request for an unapproved destination.

A rejected test must not crash the listener or leak credentials.

### Stage 4 — Failure and recovery

- Kill one peer during a transfer.
- Restart the peer with a new session identity.
- Verify stale keys and old messages are rejected.
- Verify route/tunnel reconnection and bounded retry behavior.
- Confirm the worker scheduler marks unavailable peers as unavailable rather than silently treating them as connected.

### Stage 5 — Four-worker qualification

For workers A, B, C, and D, test all six unordered pairs in both initiation directions (12 directed connection tests), plus simultaneous full-duplex traffic for the required topology. Record whether the topology is full mesh, hub-and-spoke, or relay-mediated. Do not claim full mesh if only coordinator-to-worker links passed.

## 8. Failure taxonomy and diagnostic order

Do not immediately label every timeout "firewall". Capture evidence in this order:

1. **Runner lifecycle:** Did both jobs start and remain alive at the same time?
2. **Interface:** Does the expected overlay interface exist and have the expected address?
3. **Route:** Does the route to the peer use the intended interface and next hop?
4. **Listener:** Is the expected process listening on the correct address and port?
5. **Local firewall:** Is the packet allowed by host firewall rules?
6. **Overlay/tunnel:** Is the peer authenticated and the tunnel established at both ends?
7. **NAT/runner isolation:** Can the peer initiate a new connection, or only reply on an outbound-established path?
8. **Transport:** Did TCP connect, did UDP reach the peer, and did the application parse the frame?
9. **Identity/security:** Was the correct peer admitted, and were invalid credentials rejected?
10. **Application:** Did the receiving worker acknowledge and process the message?

Use explicit failure codes such as `NO_INTERFACE`, `NO_ROUTE`, `NO_LISTENER`, `CONNECT_TIMEOUT`, `TUNNEL_AUTH_FAILED`, `PEER_AUTH_FAILED`, `FRAME_REJECTED`, `REPLAY_REJECTED`, and `PEER_LOST`. Preserve the original error and the stage at which it occurred.

## 9. Standard run report

Every networking workflow should upload a non-secret JSON report containing:

- Repository, workflow run ID, commit SHA, branch, timestamp, runner OS and worker ID.
- Peer IDs and topology; redact addresses in public artifacts if necessary.
- Selected transport path: direct, overlay, reverse tunnel, or artifact relay.
- Interface/route/listener readiness results.
- Directed connection results for A→B and B→A.
- Full-duplex result.
- Authentication and negative-test results.
- Payload bytes in each direction, SHA-256 pass/fail, latency, throughput, timeout and retry counts.
- Failure code, diagnostic stage, and cleanup result.

Never include private keys, bearer tokens, OIDC assertions, shared secrets, or raw secret-bearing configuration.

## 10. Acceptance criteria

The transport is **secure bidirectional runner communication** only when all of the following are true:

- Both workers authenticate each other using run-scoped credentials.
- Traffic is encrypted and integrity-protected.
- A can initiate to B and B can independently initiate to A, or the documented relay topology provides equivalent authenticated reachability.
- Full-duplex payload transfer passes in both directions.
- Replay, wrong-run, wrong-peer, expired-key, malformed-frame, and unauthenticated-datagram tests are rejected.
- A worker restart cannot reuse stale session credentials.
- Reports prove the exact path and results without exposing secrets.
- A two-worker pass is followed by the required four-worker topology test.

Artifact exchange alone, a successful TCP reply alone, a tunnel process starting, or a green Slurm allocation is not sufficient to satisfy this acceptance definition.

## 11. Immediate implementation sequence

1. Preserve the existing MVTCP probe as a reachability/integrity diagnostic; label it explicitly as unauthenticated and test-only.
2. Add an authenticated tunnel/session bootstrap and a two-worker A↔B test before adding load.
3. Add explicit reverse-initiation and full-duplex tests.
4. Add negative authentication/replay tests and secret-safe reports.
5. Qualify the four-worker topology.
6. Integrate the qualified transport with MHRF discovery/scheduling and then Slurm or distributed inference.

**Engineering rule:** No worker is considered connected because it has an IP address, downloaded an artifact, or started a tunnel process. A worker is connected only after authenticated peer admission and a successful application-level round trip with the expected peer identity.
