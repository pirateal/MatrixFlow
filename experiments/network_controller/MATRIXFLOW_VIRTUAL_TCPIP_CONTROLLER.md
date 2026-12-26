# MatrixFlow Virtual TCP/IP Controller (MVTCP) — Architecture Proposal

**Status:** Linux MVTCP proof-of-concept validated on two independent GitHub-hosted Linux runners. Real TUN-backed IPv4 UDP and TCP pass across the authenticated MFC1 outbound HTTPS relay; eight simultaneous TCP streams (16 KiB each direction per flow) pass with byte-exact SHA-256 verification. A deterministic one-segment TCP loss test also passed: Bob deliberately discarded Alice's first 1,024-byte data segment, observed Linux TCP retransmit the same sequence number, then completed all eight streams with exact SHA-256 verification ([run #51894304110](https://github.com/pirateal/MatrixFlow/actions/runs/51894304110)). This remains an experimental relay, not a production VPN.
**Base:** MatrixFlow Network Reverse Controller, MFC1, branch `cache-aware-matrixflow-lab`.

**Test history and handoff:** [MATRIXFLOW_MVTCP_TEST_LOG.md](MATRIXFLOW_MVTCP_TEST_LOG.md).

## Goal

Extend the proven outbound-only identity-routed MFC1 relay into a private, routed virtual IP network. Authorized devices and networks can communicate across NAT, separate subnets and inbound-firewall boundaries without exposing inbound listener ports on every endpoint.

This is an overlay network, not a merger of physical subnets. It does not bypass network policy: each endpoint or site gateway must be installed and explicitly authorized.

## Important boundary

MFC1 remains the authenticated control and relay plane: agents initiate outbound HTTPS requests and the controller routes bounded binary frames through recipient mailboxes. On top of it, the MVTCP experiment now creates real Linux network namespaces and TUN interfaces on two separate GitHub-hosted runners. The endpoints exchange actual IPv4 UDP and TCP traffic through those TUNs. Eight simultaneous TCP connections each transferred 16,384 bytes in both directions, with exact payload and SHA-256 checks at both applications. The eight-flow test is [run #51893847116](https://github.com/pirateal/MatrixFlow/actions/runs/51893847116); the four-flow predecessor is [run #51893650759](https://github.com/pirateal/MatrixFlow/actions/runs/51893650759).

This verifies a working relayed TCP/IP overlay for the tested Linux topology. It does not establish direct peer sockets, persistent connectivity beyond the temporary GitHub Actions tunnel, general internet egress, production throughput, IPv6, Windows support, relay-restart recovery, or controlled packet-loss recovery. The relay mailbox is in-memory, so messages queued but not delivered when the controller restarts are not durable.

## Verified implementation (December 2026)

The following items are implemented and tested, not merely design goals:

- MFC1 authenticated node identities and recipient ACLs, using GitHub OIDC identities in the hosted-runner workflow.
- MVT1 IPv4 packet envelope carried as binary MFC1 payload.
- Linux `/dev/net/tun` adapter and isolated per-runner network namespaces.
- Real UDP request/reply between virtual addresses `10.240.0.1` and `10.240.0.2`.
- Real TCP handshake, application data, bidirectional response, FIN/half-close and teardown.
- Four- and eight-connection concurrent TCP stress runs, with each flow moving 16 KiB in each direction and matching SHA-256 digests.
- Cleanup of temporary gateway, rendezvous comments and runner network namespaces.

The eight-flow run reported 131,072 application bytes in each direction. Bob's TUN transmit counter showed 136,064 TCP payload bytes in the return direction, including additional TCP retransmission traffic; the application still received and verified the exact 131,072-byte stream. This is not a calibrated loss test.

### Verified deterministic TCP loss recovery

[Run #51894304110](https://github.com/pirateal/MatrixFlow/actions/runs/51894304110) passed with eight simultaneous TCP connections while Bob intentionally discarded the first inbound TCP data segment. The test records the discarded segment's TCP sequence number, observes a later packet with the same sequence number, and refuses to pass unless the retransmission is observed and the application receives all eight complete streams.

The stronger bidirectional test, [run #51894556270](https://github.com/pirateal/MatrixFlow/actions/runs/51894556270), injects one data-segment drop independently at both endpoints: Bob drops an Alice-to-Bob segment and Alice drops a Bob-to-Alice segment. Each endpoint observes the original sequence number being retransmitted, and all eight streams complete with exact SHA-256 matches in both directions.

Observed markers:
- `MVTCP_TCP_FAULT_DROP_FIRST_DATA seq=1279254351 bytes=1024`
- `MVTCP_TCP_RETRANSMISSION_OBSERVED seq=1279254351 bytes=1024`
- `MVTCP_TCP_LOSS_RECOVERY_PASS seq=1279254351`
- Eight per-flow SHA-256 checks passed on Alice and Bob; each endpoint transferred 131,072 application bytes.

This proves recovery from one deliberately dropped TCP data segment in each direction under this test configuration. It does not yet prove arbitrary loss rates, random loss, reordering, congestion, or relay restart recovery.

### Verified same-flow TCP packet reordering

[Run #51896134017](https://github.com/pirateal/MatrixFlow/actions/runs/51896134017) deliberately reordered the first two data segments from one TCP connection at both TUN receive endpoints. The test holds the first segment, forwards a later segment from the same IPv4/TCP 4-tuple, then forwards the held segment. Unrelated concurrent TCP flows are forwarded normally. Both endpoints emitted `MVTCP_TCP_REORDER_PASS ... same_flow=true`, and all eight 16 KiB application streams completed with matching SHA-256 values.

An earlier test run was not accepted as proof because the first version did not bind packets to the same connection; this was corrected by keying on IPv4 source/destination addresses and TCP source/destination ports, and by making the workflow require the same-flow marker.

### Current transport and failure boundaries

The current data path uses MFC1 HTTPS request/response polling and in-memory recipient mailboxes. It is intentionally simple and has passed the real TCP tests, but it is not a high-throughput packet tunnel. Relay restarts discard queued/in-flight mailbox state; a TCP connection interrupted by a controller restart is not promised to resume. The current workflow uses a temporary public HTTPS tunnel and ephemeral runners. The next experiment deliberately drops one TCP data segment at Bob's TUN receive boundary and requires Alice's Linux TCP stack to retransmit it before the application stream can complete.

## Proposed layers

1. **MFC1 identity/control plane** — node enrollment, authenticated identity, presence, ACLs, route advertisements, configuration and health.
2. **Persistent reverse transport** — each agent initiates an outbound mutually authenticated TLS WebSocket or QUIC session to one or more controllers. HTTP long-poll can remain a bootstrap/fallback transport, not the high-throughput data path.
3. **MVTCP packet envelope** — versioned bounded binary frame carrying source virtual IP, destination virtual IP, protocol, packet ID, hop limit, payload length and integrity/authentication data. IP packet bytes remain binary.
4. **Virtual interface** — Linux TUN initially; Windows Wintun/TAP-compatible adapter later. The agent reads IP packets from TUN and writes decapsulated packets back to TUN.
5. **Overlay router** — maps virtual prefixes and destination node IDs to live reverse sessions. The controller forwards packets only to authorized destinations.
6. **Optional site gateway** — an explicitly installed agent with forwarding enabled can advertise a site subnet and route traffic for that subnet. This is how entire LAN domains join; every LAN host need not run an agent, but the gateway must be authorized and configured.

## Example address plan

Use a private, non-overlapping overlay prefix, configurable by deployment (example only: `10.240.0.0/16`). Assign stable addresses, e.g. controller/service `10.240.0.1`, worker A `10.240.0.10`, worker B `10.240.0.11`, site gateway `10.240.0.254`. Detect and reject overlap with local routes before installation. Do not assume this example prefix is free in a user's LAN.

## Packet path

- TUN emits an IP packet at node A.
- Agent validates source address and local policy, then wraps it in an authenticated MVTCP frame.
- Agent sends it over its already-established outbound TLS/QUIC session.
- Controller validates node identity, packet bounds, route, ACL and anti-spoofing rules.
- Controller forwards the opaque packet to the destination node's live session.
- Destination agent validates destination and writes the original IP packet to its TUN interface.
- TCP/UDP/ICMP operate end-to-end over the overlay; the controller does not terminate application TCP sessions.

The physical topology remains hub-and-spoke relay; the logical topology is IP-routed and peer-addressable. Optional direct QUIC paths may be added later, with relay fallback.

## Build sequence and acceptance tests

### M0 — control-plane hardening
- Durable node identity and enrollment; short-lived credentials and rotation.
- Persistent reconnecting outbound session; heartbeat, backoff and session resumption.
- Explicit per-node and per-prefix ACLs; audit events without logging payloads or secrets.
- Controller restart recovery and bounded queues/backpressure.

### M1 — packet transport without TUN
- Add MVTCP binary packet envelope and router.
- Use synthetic IPv4/IPv6 packets in tests between two independent agents.
- Verify byte-exact delivery, destination routing, sequence/replay protection, size limits and unauthorized-route rejection.
- Benchmark latency, throughput, CPU and memory; compare long-poll with persistent stream.

### M2 — Linux TUN proof
- Add Linux TUN adapter and configure a small isolated overlay prefix.
- Run two GitHub-hosted Linux runners with outbound-only sessions and exchange ICMP echo plus TCP/UDP test traffic.
- Capture TUN-side packet traces and prove original source/destination addresses survive encapsulation.
- GitHub Actions runners are ephemeral and privileged networking/TUN availability may be restricted; use a self-hosted Linux VM if hosted runners cannot create TUN devices.

### M3 — multi-site routing
- Add a controlled Linux site gateway with IP forwarding and explicit route advertisement.
- Connect two separate test subnets through the controller; verify host-to-host TCP/UDP across sites.
- Add MTU/path-MTU handling, fragmentation policy, IPv6, DNS service discovery and route withdrawal.

### M4 — Windows and production
- Windows adapter integration (Wintun), service lifecycle and signed driver distribution.
- HA controllers, durable routing state, key rotation, metrics, congestion control and operational documentation.
- Optional direct peer path (QUIC) only when connectivity permits; reverse relay remains fallback.

## Security requirements (non-negotiable)

- No open unauthenticated proxy, SOCKS proxy, generic port-forwarder or arbitrary destination relay.
- Node identity cryptographically bound to assigned virtual addresses and advertised prefixes; reject spoofed source IPs.
- Mutual authentication, end-to-end encryption between agents, replay protection and key rotation.
- Default-deny routing; explicit node/prefix/port ACLs; rate limits, packet-size caps and abuse controls.
- Controller must not expose private LAN routes or internet egress by default. Internet gateway/NAT is a separate opt-in capability with strict policy.
- Keep control-plane and data-plane privileges separate; TUN setup requires elevated privileges and should be narrowly scoped.
- Do not commit tokens, private keys or live tunnel URLs.

## HTTP/1.1 persistent agent connections

The MFC1 controller handler now uses HTTP/1.1. Because every response supplies an explicit `Content-Length`, agents can reuse their TLS connection across send/poll/ACK requests. The socket-reuse integration test passed as part of 29 CI tests ([#51897675331](https://github.com/pirateal/MatrixFlow/actions/runs/51897675331)). A cross-runner TCP run also passed with keep-alive enabled ([#51897686928](https://github.com/pirateal/MatrixFlow/actions/runs/51897686928)). Its throughput was lower than the previous batch-only run in this single comparison, so repeated controlled benchmarks are needed before treating keep-alive as a performance improvement.

## MVT1 packet batching

The live Linux TUN worker now batches up to 32 MVT1 packet frames into a bounded MVB1 envelope (maximum 128 KiB) and sends that as one MFC1 relay message. The receiver decodes and validates each inner packet before writing it to TUN, then acknowledges the outer batch. A dedicated sender queue flushes after 32 packets or a 5 ms collection window. The batch codec and limits passed 16 unit tests in [run #51897427300](https://github.com/pirateal/MatrixFlow/actions/runs/51897427300). Real UDP and eight-flow TCP tests also passed after the transport change ([TCP #51897383192](https://github.com/pirateal/MatrixFlow/actions/runs/51897383192), [UDP #51897383168](https://github.com/pirateal/MatrixFlow/actions/runs/51897383168)).

For eight concurrent TCP streams carrying 64 KiB per connection each way, application throughput improved from about 0.004 MiB/s before batching to 0.049 MiB/s at Alice and 0.045 MiB/s at Bob—approximately 11–12× under the same test topology. This remains a GitHub-hosted prototype measurement; the transport still uses HTTPS polling and in-memory mailboxes.

## Measured HTTPS-polling baseline

[Run #51896747092](https://github.com/pirateal/MatrixFlow/actions/runs/51896747092) transferred 512 KiB of application data in each direction across eight concurrent TCP connections. Alice measured 139.394 seconds (0.004 MiB/s); Bob measured 140.740 seconds (0.004 MiB/s). All byte and SHA-256 checks passed. This is a baseline for the current per-packet HTTPS polling/mailbox implementation, not a target or production benchmark. The next performance step is to batch multiple MVT1 packets into each authenticated relay message, then evaluate a persistent outbound TLS data channel.

## Performance and design caveats

- Relaying every packet through one controller adds latency and consumes controller bandwidth; it is not equivalent to a physical LAN or shared RAM.
- TCP-over-TCP tunneling can cause head-of-line blocking; prefer packet datagrams over QUIC or a framed persistent stream with careful congestion/backpressure.
- MTU must account for encapsulation overhead. Start with conservative MTU and test PMTU; do not silently fragment arbitrary packets.
- GitHub-hosted runner success proves a test topology only; it is not a persistent production network service.

## GitHub-hosted runner networking findings

GitHub's current Actions documentation confirms that hosted runners have public-internet access and documents two supported private-networking patterns: an OIDC-authenticated API gateway, and a WireGuard overlay. The WireGuard example is a real network-layer overlay, but GitHub notes that it requires a well-known reachable endpoint, UDP connectivity, securely provisioned keys, and is one-to-one unless higher availability or throughput is added.

For MatrixFlow's ephemeral hosted-runner experiments, the outbound-only MFC1 relay remains the most practical baseline:
- Every runner independently establishes outbound HTTPS; no runner needs an inbound public listener.
- The controller authenticates each runner and forwards bounded MVT1 packet envelopes to the other runner.
- The Linux TUN adapter injects received IPv4 packets into each runner's isolated network namespace.
- TCP is carried as ordinary IPv4 protocol-6 packets through this relay; it must be tested with both endpoints explicitly configured for TCP and with a TCP-specific acceptance marker.
- This is a relayed virtual network, not a direct WireGuard peer link. A future persistent MatrixFlow gateway could optionally provide a reachable UDP endpoint for a WireGuard comparison, but that is not required for the outbound HTTPS architecture.

References:
- GitHub Actions private networking: https://docs.github.com/en/actions/concepts/runners/private-networking
- GitHub's WireGuard overlay guide: https://docs.github.com/en/actions/how-tos/manage-runners/github-hosted-runners/connect-to-a-private-network/connect-with-wireguard

## M2 implementation record (adapter foundation)

- `tun_adapter.py` — minimal Linux TUN descriptor adapter using `TUNSETIFF`, `IFF_TUN` and `IFF_NO_PI`; exposes packet read/write and explicit close/context-manager lifecycle. It does not alter host addresses or routes automatically.
- `test_tun_adapter.py` — mocked unit tests for ioctl flags, descriptor cleanup, packet I/O, platform checks and input validation.
- The GitHub Actions self-test compiles the adapter and runs its unit tests alongside the relay tests. These tests do not require elevated privileges and do not prove that `/dev/net/tun` is available on hosted runners.

**Next M2 acceptance gate:** create a disposable TUN device with narrowly scoped `sudo ip tuntap`, configure only an isolated test prefix, then prove real UDP/TCP packet delivery through two TUN endpoints. If GitHub-hosted runners block TUN or required capabilities, move this test to a dedicated self-hosted Linux VM rather than weakening runner security.

## M1 implementation record

The first packet-plane primitive is now in:
- `ip_packet.py` — versioned MVT1 binary envelope for synthetic IPv4/IPv6 packets, bounded payloads, SHA-256 corruption detection, packet IDs and hop limits.
- `OverlayRouter` — longest-prefix destination lookup plus authenticated-node source-prefix checks, duplicate-route rejection and hop-limit enforcement.
- `test_ip_packet.py` — deterministic round-trip, corruption, truncation, size-limit, route-selection and anti-spoofing tests.

The network-controller GitHub Actions self-test compiles the packet and TUN adapter modules and runs the MFC1, MVT1 packet, relay integration and TUN-adapter unit suites.

**M1 acceptance:** complete for the current prototype. The `test_mvtcp_relay.py` test connects two real `NetworkAgent` instances to a local controller, routes a synthetic IPv4 packet from Alice to Bob, sends its MVT1 frame through MFC1, verifies byte-exact receipt and decoded packet equality, then checks the acknowledgement. CI also verifies the eight-worker 56/56 exchange. This remains an application-level relay test: the packet is synthetic and is not read from or injected into an OS network interface. M2 remains the first real OS-level IP connectivity milestone.

## First implementation target

M1 is complete for the prototype: packet-envelope/router tests plus two-agent MVT1-over-MFC1 relay integration. M2 now has a minimal Linux TUN adapter and unprivileged unit tests. Next, validate actual kernel TUN creation and isolated TCP/UDP traffic before attempting multi-runner transparent routing. Keep interface creation and route changes explicit and tightly scoped.


## ACK piggybacking in the MFC1 receive loop

The MVTCP receiver now acknowledges the previously delivered MFC1 batch in the same HTTPS request that polls for the next batch. NetworkAgent.receive() accepts an optional acknowledge_id; the controller validates and applies that acknowledgement before waiting for the next message. The TUN worker retains the pending message ID between polls and explicitly ACKs the final pending frame during shutdown.

The MFC1 self-test passed 30 tests, including the combined ACK-and-next-poll integration test ([#51897992238](https://github.com/pirateal/MatrixFlow/actions/runs/51897992238)). A live eight-flow cross-runner TCP regression also passed, including same-flow out-of-order delivery and all byte/hash checks ([#51897992186](https://github.com/pirateal/MatrixFlow/actions/runs/51897992186)). This removes a separate HTTP request per received batch. It is a protocol-efficiency improvement; current measurements do not yet establish a throughput improvement over packet batching alone.


## Eight-flow 256 KiB sustained TCP test

The cross-runner TCP stress test now transfers 256 KiB per connection across eight concurrent sockets. [Run #51898321420](https://github.com/pirateal/MatrixFlow/actions/runs/51898321420) passed with 2 MiB application data in each direction (4 MiB total), all eight per-flow SHA-256 checks, same-flow out-of-order delivery at both endpoints, all response bytes drained, eight FIN packets, and successful gateway/cleanup jobs. Alice measured 0.050 MiB/s and Bob 0.057 MiB/s in this sample. This is a hosted-runner prototype measurement, not a production throughput claim.


## Eight-flow 1 MiB-per-flow TCP stress test

[Run #51898601363](https://github.com/pirateal/MatrixFlow/actions/runs/51898601363) passed with eight concurrent TCP sockets transferring 1 MiB per connection in each direction (8 MiB each way, 16 MiB total application payload). All eight SHA-256 checks matched at both endpoints, same-flow reordering passed at Alice and Bob, all response bytes drained, and all eight FIN packets were observed. Alice measured 0.062 MiB/s and Bob 0.076 MiB/s in this hosted-runner sample. This verifies a longer workload, not production throughput.


## Controlled receive-side TCP delay/jitter test

The worker supports test-only fixed delay and deterministic sequence-derived jitter for inbound TCP data segments. With 1 ms base delay plus 0–2 ms jitter at both endpoints, the eight-flow 256 KiB-per-flow test passed ([#51899986441](https://github.com/pirateal/MatrixFlow/actions/runs/51899986441)): 2 MiB application data each way, all eight hashes, same-flow reordering, and complete FIN drain. Alice measured 0.015 MiB/s and Bob 0.019 MiB/s in this sample.

The larger 1 MiB-per-flow delay attempt [#51899337994](https://github.com/pirateal/MatrixFlow/actions/runs/51899337994) timed out and is not a pass. The current injector sleeps inside the relay receive thread, so it adds head-of-line blocking as well as packet delay. A scheduled delayed-delivery queue is needed before treating this as a realistic WAN jitter test or comparing throughput.


## Non-blocking delayed-packet scheduler

The initial deterministic delay injector slept in the relay receive loop and caused head-of-line blocking. It has been replaced by a bounded due-time heap and a separate TUN delivery thread. The receiver schedules delayed TCP payload packets and continues polling MFC1; the delivery thread writes packets to TUN when their due times arrive. The queue is capped at 4,096 packets, and shutdown drains it after the relay receiver has stopped.

With 1 ms base delay plus 0–2 ms deterministic jitter, [run #51900544871](https://github.com/pirateal/MatrixFlow/actions/runs/51900544871) passed eight concurrent 256 KiB TCP streams in both directions, all eight hashes, same-flow reordering at both endpoints, complete response drain, and matching scheduled/delivered counts. Alice measured 0.051 MiB/s and Bob 0.056 MiB/s. This improved on the earlier synchronous-delay test, but is still a hosted-runner test sample rather than a calibrated WAN model.


## Eight-flow 1 MiB test with scheduled delay/jitter

After moving delayed delivery out of the relay receive thread, [run #51900822529](https://github.com/pirateal/MatrixFlow/actions/runs/51900822529) passed eight concurrent 1 MiB TCP streams in both directions with 1 ms base delay plus 0–2 ms deterministic jitter at both endpoints. All eight hashes, same-flow reordering, scheduled/delivered packet counts, response drain and cleanup passed. Alice measured 0.049 MiB/s and Bob 0.057 MiB/s. This succeeds where the earlier blocking-delay implementation timed out; the test remains a deterministic receive-edge impairment, not a full WAN emulator.
