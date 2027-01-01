# MatrixFlow Internal Runner Network and Routing Design

**Status:** Internal TLS/Mux relay, four-worker IPv4 overlay, and worker/ingress recovery are hosted-qualified; direct QUIC is pair-only experimental; browser HTTP-to-MatrixFlow service routing and production public ingress remain unqualified.  
**Branch:** `matrixflow-internal-network-secure-v1`  
**Updated:** 2026-12-30

**Scenario audit:** [NETWORK_SCENARIO_MATRIX.md](NETWORK_SCENARIO_MATRIX.md)

## 1. Objective

Build a private, run-scoped network fabric between ephemeral MatrixFlow workers. The internal network must be authenticated, encrypted, bidirectional, bounded, observable, and independent of any public ingress provider.

Cloudflare is an optional reachability edge for environments where the controller cannot accept direct inbound connections. It is not the worker identity authority, not the route-policy engine, and not a substitute for end-to-end encryption.

The qualification sequence is:

1. Local TLS and multiplexing tests.
2. Two independent workers, each opening a new routed connection to the other.
3. Two-worker full-duplex and disconnect/reconnect tests.
4. Four-worker TUN overlay, with each worker testing every other worker.
5. Slurm and distributed CPU workloads over the qualified overlay.
6. Only then, controlled external ingress through a named Cloudflare Tunnel.

## 2. Existing runner constraint and chosen topology

Ordinary hosted runners are commonly behind NAT and platform network isolation. A worker cannot be assumed to accept unsolicited inbound TCP. Previous direct inbound attempts timed out; that is evidence of an unsuccessful path, not proof of one particular firewall or NAT cause.

The practical topology is therefore a controller-routed overlay:

- Each worker creates an **outbound** connection to the controller.
- The controller associates that connection with a run-scoped worker identity.
- MuxTunnel creates bounded logical streams over the worker's single encrypted channel.
- The controller opens a matching stream to the target worker and relays bytes.
- Both workers can independently initiate streams, so application communication is bidirectional even though neither runner needs a public listener.

This is a logical peer network implemented as hub-and-spoke transport. It is **not** a direct physical full mesh between runner VMs. Direct worker-to-worker connections may be added later as an optimization, with the authenticated controller relay retained as fallback.

## 3. Layered architecture

| Layer | Responsibility | Trust boundary |
|---|---|---|
| GitHub Actions control plane | Create jobs, provide short-lived `GITHUB_TOKEN`, coordinate worker/run metadata | GitHub API |
| Rendezvous record | Publish run ID, repo/ref/SHA, worker set, expiry, WebSocket URL, controller certificate fingerprint | Authenticated GitHub API; no secrets in comment |
| Edge ingress | Forward WSS/WebSocket traffic to controller when direct inbound is unavailable | Cloudflare may terminate the outer TLS connection |
| Inner relay channel | TLS 1.3 over the WebSocket byte stream; worker pins controller certificate SHA-256 before sending its GitHub token | End-to-end worker-to-controller encryption |
| Direct peer candidate | STUN server-reflexive IPv4 candidate plus synchronized outbound UDP punching; candidate records are exchanged over GitHub HTTPS | Pairwise X25519/HKDF key; AES-256-GCM sealed endpoints; HMAC-authenticated probe/ACK |
| Direct QUIC data path (experimental) | QUIC v1/v2 over the same punched UDP socket; TLS 1.3; pinned run-scoped CA and DNS SAN | Each stream's first frame is HMAC-authenticated using the pairwise run key |
| Peer admission | Validate one-time nonce proof, repository, run, branch/SHA, worker ID, and active Actions job | GitHub Actions API and run-scoped peer identity |
| Multiplexing | MuxTunnel framed streams on relay; QUIC bidirectional streams on direct path | Per-stream limits and session fencing |
| Routing | Worker-ID allowlists, virtual worker addresses, route/service mapping | Controller route policy on relay; explicit pairwise authorization on direct QUIC |
| Worker data plane | TUN IPv4 packets or named TCP services on relay; tested QUIC stream echo on direct pair | Fixed private worker subnet / service allowlist |
| Workload | Slurm, CPU tasks, MatrixFlow message transport | Only after peer admission |

### Why inner TLS is required

The earlier implementation used WebSocket Secure (WSS) from workers to Cloudflare, with Cloudflare forwarding to the local controller. The outer TLS session ends at the Cloudflare edge. Without a second encrypted layer, the edge could inspect the worker hello, including the raw GitHub token, and the relayed application traffic.

The new `TLSByteStream` wraps TLS 1.3 **inside** the WebSocket byte stream. The controller generates a short-lived certificate for each run and publishes its SHA-256 fingerprint in the GitHub rendezvous comment. A worker obtains that record over the authenticated GitHub API, establishes TLS 1.3, and rejects any certificate whose fingerprint does not match. The worker sends its GitHub token only after that pin check.

The controller does not request a worker TLS client certificate in this prototype. Worker identity is instead authenticated by validating the short-lived GitHub Actions token and the worker's current job identity over the inner TLS channel. This is server-certificate pinning plus application-level worker authentication, **not mTLS**.

Cloudflare can still observe connection metadata such as timing, sizes, and the destination hostname, and it can interrupt or deny the relay. It cannot read the inner TLS application bytes or impersonate the pinned controller without changing the authenticated GitHub rendezvous record.

### Direct UDP and QUIC upgrade — experimental, hosted-tested for one peer pair

The team has separately demonstrated a direct IPv4 UDP path between one `ubuntu-x64` and one `ubuntu-arm64` GitHub-hosted runner. The run-scoped GitHub rendezvous exchanges ephemeral X25519 public keys, derives a pairwise HKDF-SHA256 key locally, and seals STUN candidates with AES-256-GCM. A synchronized punch is followed by HMAC-authenticated probe/ACK packets. The endpoint IP/port is never put in public logs or artifacts.

A hosted direct-QUIC test then reused that exact UDP socket (to preserve the NAT mapping). It used pinned `aioquic==1.10.0`, TLS 1.3 and ALPN `matrixflow-quic/1`. The server certificate was signed by a one-run CA delivered only inside the pairwise encrypted rendezvous record. The client validates that CA and the worker DNS SAN. Every bidirectional QUIC stream begins with an HMAC-SHA256 authentication frame bound to the run session and QUIC stream ID.

Hosted qualification: [Actions run 52472462077](https://github.com/pirateal/MatrixFlow/actions/runs/52472462077), both worker jobs passed. Four streams transferred 1 MiB, with matching SHA-256 digests on both ends. Client-reported QUIC TLS handshake: 135.395 ms; QUIC PING RTT: 65.678 ms p50 / 65.855 ms p95; 1 MiB transfer time 0.8959 s (approximately 9.36 Mbit/s in this small test). Direct UDP probe traffic observed one lost probe/ACK among 100 on the ARM side, but no invalid packets; QUIC's reliable stream payload and digest checks all completed.

This is **not yet an automatic transport upgrade or failover implementation**. The direct path is qualified only for this tested two-host pair, not arbitrary NAT types or a four-worker mesh. The current probe uses one public STUN server; it is not a full ICE implementation and does not yet include TURN or multi-candidate selection. The existing controller-relayed TLS/MuxTunnel path remains the default and required fallback.

## 4. Identity and session lifecycle

Each connection is tied to:

- repository full name;
- workflow run ID;
- branch and commit SHA;
- registered worker ID;
- the active Actions job name for that worker;
- fresh controller challenge nonce;
- run-specific controller certificate fingerprint;
- rendezvous expiry.

The controller checks the GitHub API using the presented job token. The token must be able to read the specified Actions run and its jobs. The run repository, run ID, branch, SHA, and active worker job must match. The HMAC proof binds the fresh nonce, worker ID, and run ID.

Admission is fail-closed. A worker is not considered connected because it has a virtual IP, published rendezvous, or a running tunnel process. It is connected only after:

1. pinned TLS 1.3 has completed;
2. the controller validates the run and worker job;
3. the worker receives its own `welcome`;
4. MuxTunnel is established;
5. the worker opens its allowed data-plane stream;
6. an application-level transfer returns the expected bytes.

The controller certificate private key is generated in the controller job's temporary directory, has restricted file permissions, is never published, and is deleted during cleanup. Worker tokens, private keys, and OIDC assertions must never be printed, put in command-line arguments, uploaded as artifacts, or committed.

## 5. Routing model

### 5.1 Two-worker service route

`VirtualPortRegistry` maps a fixed virtual IPv4 address to a worker ID and maps a small TCP port allowlist to named services. The initial test uses TCP port `19391` and the `echo` service only.

A worker cannot ask the controller to connect to an arbitrary host or port. The controller resolves the requested virtual address, checks that the source worker is allowed to reach that target, and opens the named service on the target's authenticated MuxTunnel session. No shell, arbitrary SOCKS proxy, arbitrary destination, or internet gateway is exposed.

The two-worker qualification has two independent route initiations:

- worker-01 opens a fresh stream to worker-02;
- worker-02 opens a fresh stream to worker-01.

Each transfer verifies returned bytes and SHA-256, then reports its result to the controller.

### 5.2 Four-worker IPv4 overlay

The TUN overlay uses a fixed private virtual subnet:

| Worker | Overlay IPv4 |
|---|---|
| worker-01 | 10.239.0.11 |
| worker-02 | 10.239.0.12 |
| worker-03 | 10.239.0.13 |
| worker-04 | 10.239.0.14 |

The current packet switch:

- accepts only registered workers;
- validates that packet source IP matches the authenticated worker's assigned address;
- routes only to registered overlay destination addresses;
- drops unknown destinations;
- accepts only ICMP, TCP, and UDP at this prototype stage;
- enforces an MTU of 1400 bytes and bounded per-node/global traffic quotas;
- does not forward the host default route or arbitrary internet traffic.

The overlay is centrally relayed through the controller. A worker may communicate with any registered peer, but the packets travel over the controller's authenticated worker links. This supports Slurm's fixed internal port policy and other approved cluster services without exposing those ports publicly.

### 5.3 Route policy boundaries

Keep the following distinctions in reports:

- **Direct:** verified worker-to-worker socket path.
- **Controller relay:** an authenticated worker stream routed via the MatrixFlow controller.
- **TUN overlay:** IPv4 traffic routed through the MatrixFlow packet switch over authenticated worker streams.
- **Artifact relay:** storage-mediated exchange, not a live network data plane.

A successful reply over an A-initiated stream does not prove that B can independently initiate a new stream to A. Record the two initiation directions separately.

## 6. Cloudflare edge policy

The current runner prototype uses a temporary Cloudflare Quick Tunnel only as an outbound-established ingress path to the controller. Keep it bound to a loopback controller listener, with only the specific WebSocket endpoint available.

Before a permanent external endpoint is enabled:

- use a named, managed Cloudflare Tunnel rather than a random Quick Tunnel hostname;
- configure a dedicated hostname and a narrow ingress rule for the worker WebSocket endpoint;
- add Cloudflare Access or an equivalent edge admission rule for the intended callers;
- retain inner TLS pinning and run-scoped worker authorization even when Access is enabled;
- apply rate limits and connection limits;
- do not expose the TUN subnet, Slurm ports, worker echo services, arbitrary proxying, or controller administration routes;
- do not enable general private-network routing or advertise worker routes to external clients;
- log edge connection metadata without credentials or payload contents.

Cloudflare Access protects the edge; the MatrixFlow inner TLS and worker admission protect the worker fabric. Neither should be treated as a replacement for the other.

## 7. Failure diagnosis

Classify a failed connection in this order:

1. runner lifecycle: both jobs active at the same time;
2. rendezvous: correct run, branch, SHA, and non-expired URL record;
3. DNS and edge reachability: controller hostname and ingress reachable;
4. WebSocket handshake: correct path and protocol upgrade;
5. inner TLS: TLS 1.3 negotiated and certificate pin matched;
6. peer admission: nonce proof, GitHub run, worker ID, and active job accepted;
7. MuxTunnel: bounded stream OPEN/OK and heartbeat;
8. route policy: worker address, service name, port, and source-target mapping accepted;
9. data plane: both directions, bytes, digests, latency, and reconnect state;
10. application: destination workload processed and acknowledged the request.

Use explicit failure codes such as `RENDEZVOUS_NOT_FOUND`, `EDGE_UNREACHABLE`, `WS_UPGRADE_FAILED`, `TLS_HANDSHAKE_FAILED`, `TLS_PIN_MISMATCH`, `PEER_AUTH_FAILED`, `WRONG_RUN`, `WRONG_WORKER_JOB`, `MUX_OPEN_FAILED`, `ROUTE_DENIED`, `PEER_LOST`, and `PAYLOAD_MISMATCH`.

## 8. Test plan and acceptance gates

### Gate A — Local transport
- TLS 1.3 succeeds over a local socket pair.
- Correct pin is accepted; incorrect/malformed pin is rejected.
- Bidirectional payload transfer succeeds.
- Shutdown interrupts a blocked TLS reader.
- MuxTunnel stream tests pass.

### Gate B — Two hosted workers
- Both workers independently authenticate into the same run.
- worker-01 → worker-02 succeeds on a newly opened stream.
- worker-02 → worker-01 succeeds on a separate newly opened stream.
- Both responses match expected bytes and SHA-256.
- Invalid pin, wrong run, wrong worker, duplicate worker, and unauthenticated access are rejected.
- Worker and controller teardown leave no active tunnel or reusable credentials.

### Gate C — Four-worker overlay
- All four workers authenticate independently.
- Every worker sends to every other worker and receives from each.
- Reports distinguish all directed paths and transfer digests.
- Source-IP spoofing, unknown destination, unsupported protocol, oversized packet, and traffic-quota violations are rejected.
- No default route or arbitrary internet forwarding is present.

### Gate D — Workloads and external edge
- Existing Slurm port-policy and scheduler tests pass over the secure TUN overlay.
- MHRF / distributed CPU workload integration runs only after Gate C.
- External Cloudflare hostname/Access configuration is reviewed and tested separately; no internal peer port is made public.

**Current status:** hosted two-worker reciprocal TLS relay, four-worker TUN overlay, worker/ingress recovery, direct UDP probe, and one direct QUIC pair have all been qualified in their stated test scopes. The direct QUIC experiment completed 1 MiB over four HMAC-authenticated QUIC streams between x64 and ARM64 runners using TLS 1.3 and a run-scoped CA. It has not yet been integrated as an automatic direct-path upgrade or given a relay fallback transition; the secure TLS/MuxTunnel controller relay remains the normal data plane. Four-worker direct UDP/QUIC, full ICE/TURN, controller failover, and production named Cloudflare Tunnel/Access exposure remain outstanding. Do not call the system production-deployed or universally qualified.

## 9. Direct UDP/QUIC hosted qualification (2026-12-29)

- Direct UDP candidate exchange and probe: [run 52470056723](https://github.com/pirateal/MatrixFlow/actions/runs/52470056723), two hosted workers, X25519/HKDF + AES-GCM rendezvous, synchronized STUN punch, authenticated probes and acknowledgements.
- Authenticated direct QUIC transport: [run 52472462077](https://github.com/pirateal/MatrixFlow/actions/runs/52472462077), both worker jobs passed; four bidirectional streams; 1 MiB; matching hashes; TLS 1.3; run-scoped private CA; DNS SAN validation; HMAC on every stream.
- Hardened repeat with per-stream HMAC and corrected handshake measurement: [run 52472462077](https://github.com/pirateal/MatrixFlow/actions/runs/52472462077) is the hosted proof for the currently committed code. Companion secure network preflight [run 52472462013](https://github.com/pirateal/MatrixFlow/actions/runs/52472462013) passed.
- Current direct QUIC implementation files are `direct_quic_transport.py`, `direct_quic_transport_test.py`, and the post-punch call in `direct_udp_probe.py`.
- This does not yet prove direct reachability for four hosted runners, seamless relay-to-direct migration, automatic failback, or production NAT traversal across arbitrary host pairs.

## 10. Validation evidence (2026-12-28 UTC)

The GitHub Actions local preflight at commit `92198f39ea856d51ecca02ab67a623d9c4bc91dc` passed:

- TLS byte-stream suite: 5 tests, including TLS 1.3, correct pin, wrong-pin rejection, bidirectional transfer, and shutdown interruption.
- Multiplexer suite: 4 concurrent streams, each transferring 262,165 bytes, with per-stream SHA-256 verification.
- Two-peer reverse-bridge integration: worker-01 → worker-02 and worker-02 → worker-01 each transferred 262,180 bytes and returned the expected digest:
  - worker-01 → worker-02: `1dd469ad64e4502b9abe90c53951b6ad7fd86b69fcdd4b92c843ba3793958c73`
  - worker-02 → worker-01: `9c36afedd9a44be2cee4a5830121687e470d4cd9e0893337fa0d04f61fd2f3bf`
- Router/handshake unit suite: 12 tests passed, covering source-IP spoofing, unregistered destinations, unsupported protocols, MTU, both packet directions, and worker admission.
- Four-client local TUN/Mux integration: 4 authenticated local test clients, 8 directed IPv4 packets, 8,684 bytes, SHA-256 `1fb9d5959e50ff5ee03ee8715b9398896e80851ec492fa14a5d15bd7d467c750`.

These integration tests use local sockets and simulated workers inside one hosted runner. They validate code paths, not network connectivity between distinct GitHub runner VMs.

The hosted two-runner test passed in Actions run [#20](https://github.com/pirateal/MatrixFlow/actions/runs/52351069881):

- Controller published a run-scoped rendezvous record with an ephemeral TLS certificate fingerprint.
- Both independent worker jobs found that record and completed the pinned TLS 1.3 handshake and GitHub Actions worker admission.
- worker-01 → worker-02 transferred 262,180 response bytes; SHA-256 `1dd469ad64e4502b9abe90c53951b6ad7fd86b69fcdd4b92c843ba3793958c73`.
- worker-02 → worker-01 transferred 262,180 response bytes; SHA-256 `9c36afedd9a44be2cee4a5830121687e470d4cd9e0893337fa0d04f61fd2f3bf`.
- The controller recorded both route reports and emitted `REMOTE_TCP_ROUTE_PASS`; both worker jobs emitted `route_pass: true` and `service_pass: true`.

The first attempts exposed a temporary Quick Tunnel DNS failure. A system-DNS-only readiness gate reproduced it; the later system-DNS plus HTTPS DoH readiness gate passed, after which both hosted workers connected. The successful workflow used a temporary Quick Tunnel only as the relay edge. This does not yet qualify the four-host TUN/Slurm overlay, reconnect/failure handling, or a permanent named Cloudflare Tunnel/Access deployment.

The first four-distinct-runner qualification attempt had a successful local preflight and all four workers reported that their Linux TUN devices, virtual addresses, and MTU were available. That run was cancelled while the controller was still in tunnel-readiness setup; it produced no four-host data-plane result. The second attempt also passed preflight, but its controller job failed immediately because the inline DNS script did not add `experiments/network_node` to Python's import path before importing `reverse_tcp_bridge`. That failure is a workflow-script error, not a network result. The missing path was added in commit `3195deea7e77a27c3cb0e716d19ef77f44add6b1`. The corrected qualification run is queued behind the previous workflow's worker jobs. Do not infer any four-host connectivity result from these attempts.

## 11. Engineering invariants

1. No raw worker credential is sent before the pinned inner TLS handshake.
2. No route is accepted based only on a caller-supplied IP address.
3. Every route resolves from an authenticated worker identity to a registered peer/service.
4. The controller never becomes a general-purpose proxy or public IP gateway.
5. Public edge access is separate from private worker membership and application authorization.
6. Every connection and report is scoped to one workflow run and expires with it.
7. A result is reported per direction, not inferred from reverse traffic on an existing stream.
8. Start with two workers and short transfers; scale to four only after the first gates pass.

## 12. Current achievement record and recovery boundary (2026-12-29)

The durable, run-linked networking achievement ledger is [ACHIEVEMENT_LEDGER.md](ACHIEVEMENT_LEDGER.md). Read it before repeating work. It is the current source of truth for the hosted two-worker relay, four-worker overlay, Pinggy/Cloudflare recovery, Slurm qualification, direct UDP and authenticated direct QUIC.

Latest verified hosted evidence:
- Four-runner secure overlay plus distributed Mandelbrot: [Actions run 52471109657](https://github.com/pirateal/MatrixFlow/actions/runs/52471109657), all six jobs passed; all 12 directed worker routes passed; 648 packets / 428,232 bytes, zero drops; 1,048,576-pixel image matched the serial reference SHA-256.
- Two-worker reciprocal encrypted relay: [Actions run 52351069881](https://github.com/pirateal/MatrixFlow/actions/runs/52351069881), controller and both worker jobs passed; independent 262,180-byte routes in both directions with matching SHA-256.
- Worker-disconnect recovery over Pinggy and Cloudflare, plus Cloudflare tunnel-process restart/replacement-hostname recovery: [Pinggy run 52461849617](https://github.com/pirateal/MatrixFlow/actions/runs/52461849617), [Cloudflare recovery run 52461849622](https://github.com/pirateal/MatrixFlow/actions/runs/52461849622), and [three-generation ingress restart run 52464302657](https://github.com/pirateal/MatrixFlow/actions/runs/52464302657).
- Direct UDP plus authenticated QUIC: [Actions run 52472462077](https://github.com/pirateal/MatrixFlow/actions/runs/52472462077), x64 and ARM64 hosted runners; pairwise X25519/HKDF/AES-GCM rendezvous; TLS 1.3 with run-scoped CA/SAN; per-stream HMAC; four bidirectional streams, 1 MiB, SHA-256 verified on both ends.
- Secure preflight: [Actions run 52472462013](https://github.com/pirateal/MatrixFlow/actions/runs/52472462013), passed TLS, multiplexing, router-policy, four-client TUN, generation fencing, and Slurm policy/parser tests.

The controller supervisor and worker-generation rejoin path have hosted recovery evidence for the tested worker and ingress failures. This does not prove controller-process failover or durable in-flight task replay. Direct QUIC is currently a tested two-host data path only; seamless relay-to-direct upgrade/fallback and four-host direct mesh are not yet implemented/qualified. Keep Cloudflare named-tunnel production exposure disabled until a dedicated permanent-hostname and Access-policy review/qualification is complete.


## 13. Dashboard HTTP ingress integration status (2026-12-30)

The full scenario-by-scenario evidence and next acceptance tests are in [NETWORK_SCENARIO_MATRIX.md](NETWORK_SCENARIO_MATRIX.md). Read it before changing a provider or rerunning a tunnel experiment.

A recent static dashboard runner attempt, [run 52564825422](https://github.com/pirateal/MatrixFlow/actions/runs/52564825422), started a local Python HTTP server successfully and allocated a Cloudflare Quick Tunnel hostname. Cloudflare's edge connectivity prechecks passed, but the external page-content check failed and the hosted runner stopped. The workflow suppressed curl's useful failure detail, so this run does not establish whether the public failure was DNS, HTTP status, redirect, or wrong response content.

That dashboard workflow pointed Cloudflare directly at `python http.server`. It did not use the MatrixFlow ingress watchdog, pinned inner TLS, worker admission, MuxTunnel, or IPv4 packet router. The failure therefore does not invalidate the independently hosted-qualified MatrixFlow WebSocket ingress and worker overlay.

A prior Operations Console page was separately confirmed viewable by the operator. That is evidence that a page was reachable, not proof that all dashboard buttons, live telemetry, or browser-to-worker routes worked. The clean static Swarm dashboard is another artifact and currently has no authenticated worker API gateway.

The required architecture is a controller-side HTTP gateway on a separate browser-facing endpoint. It should serve the UI and expose a same-origin API, authenticate the operator, enforce request policy and audit, then open only a configured, generation-bound named Mux service stream to the worker API. Keep `/mfrpc` dedicated to MatrixFlow worker sessions. Do not expose arbitrary host/port proxying or raw Ollama endpoints.

The public HTTP qualification must report DNS answers/errors, curl exit status, HTTP status, redirect target, exact content marker and origin access-log observation. Do not publish a temporary address merely because a tunnel process printed one.


The verifier itself has since been improved on the separate Swarm UI branch: [commit 6f01270](https://github.com/pirateal/MatrixFlow/commit/6f01270eb345318176efeb9e1ba81bc6c72ad1af) records DNS lookup, curl exit, HTTP status, redirect, remote IP, response marker and origin logs. The follow-up runner attempt is [run 52567054021](https://github.com/pirateal/MatrixFlow/actions/runs/52567054021); it had reached public-response verification at the time of this update, but no externally verified URL was yet available.


## Operations runbook

The maintained operator-facing workflow is now consolidated in
[NETWORK_OPERATIONS_RUNBOOK.md](NETWORK_OPERATIONS_RUNBOOK.md). It maps each
networking responsibility to its existing implementation, defines worker and
controller lifecycle, documents generation-based reconnect, distinguishes
relay/TUN/direct/artifact paths, and records the operational safety rules.

The runbook is additive to this architecture record. If a historical section
describes an earlier prototype, use the current component map and explicit
qualification boundaries in the runbook before deploying or extending it.
