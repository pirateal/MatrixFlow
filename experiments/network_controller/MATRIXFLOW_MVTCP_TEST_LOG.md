# MatrixFlow MVTCP — Engineering Test Log and Handoff

**Repository:** `pirateal/MatrixFlow`  
**Branch:** `cache-aware-matrixflow-lab`  
**Last updated:** 2026-12-26  
**Purpose:** durable record of implementation, verified achievements, exact CI runs, current limitations and next experiments. Read this file before repeating network experiments.

## 1. Executive status

MatrixFlow's MVTCP prototype now carries real IPv4 TCP and UDP traffic between two separate GitHub-hosted Linux runners. Each runner creates its own Linux network namespace and TUN interface. The endpoints initiate outbound HTTPS connections to the authenticated MFC1 relay; MFC1 forwards binary MVT1 packet envelopes between their mailboxes.

This is a working relayed virtual-network demonstrator. It is **not** a production VPN, a direct peer-to-peer socket, a persistent service, or unrestricted internet gateway.

## 2. Architecture and source files

- `experiments/network_controller/controller.py` — MFC1 relay/controller, authenticated users, ACLs, bounded in-memory mailboxes.
- `experiments/network_controller/agent.py` — outbound HTTPS client, IPv4 connection selection, polling, binary send/receive, ACK and retry handling.
- `experiments/network_controller/protocol.py` — MFC1 binary message frame and integrity checks.
- `experiments/network_controller/ip_packet.py` — MVT1 IPv4 packet envelope, encoding/decoding and packet validation.
- `experiments/network_controller/tun_adapter.py` — Linux TUN adapter.
- `experiments/network_controller/mvtcp_tun_worker.py` — endpoint process: network namespace, TUN setup, MFC1 agents, packet forwarding, TCP/UDP application tests and fault injection.
- `experiments/network_controller/mvtcp_tcp_stress.py` — concurrent TCP echo server/client and byte/hash assertions.
- `.github/workflows/matrixflow-mvtcp-cross-runner.yml` — UDP cross-runner TUN test.
- `.github/workflows/matrixflow-mvtcp-cross-runner-tcp.yml` — TCP cross-runner stress and fault-injection test.
- `MATRIXFLOW_VIRTUAL_TCPIP_CONTROLLER.md` — architecture, security boundaries and planned stages.
- `README.md` — network-controller overview and key verified milestones.

### Data path

1. Alice and Bob run on separate hosted Linux VMs.
2. Each worker creates an isolated network namespace and a Linux TUN interface.
3. Each worker authenticates to the relay with a distinct GitHub OIDC audience.
4. The local Linux TCP/IP stack emits normal IP packets to TUN.
5. The worker validates virtual source/destination addresses and wraps the original IP packet in MVT1.
6. MFC1 transports the binary packet through authenticated recipient mailboxes over outbound HTTPS.
7. The receiving worker validates the sender and virtual IP pair, then writes the original packet into its TUN.
8. Linux TCP/UDP stacks and ordinary applications run at the endpoints; MFC1 does not terminate TCP.

Test overlay addresses: Alice `10.240.0.1`, Bob `10.240.0.2`. The example prefix is for isolated tests only; deployments must detect overlap with local routes.

## 3. Verified achievements

| Capability | Run | Result |
|---|---|---|
| Two independent runners exchanged real UDP request/reply through separate TUNs | [#51884987529](https://github.com/pirateal/MatrixFlow/actions/runs/51884987529) | PASS |
| One real cross-runner TCP connection and bidirectional echo | [#51889899951](https://github.com/pirateal/MatrixFlow/actions/runs/51889899951) | PASS |
| 16 KiB bidirectional TCP stream, multi-segment, byte/hash verified | [#51890074510](https://github.com/pirateal/MatrixFlow/actions/runs/51890074510) | PASS |
| Four simultaneous TCP connections, 16 KiB per flow each direction | [#51893650759](https://github.com/pirateal/MatrixFlow/actions/runs/51893650759) | PASS |
| Eight simultaneous TCP connections, 16 KiB per flow each direction | [#51893847116](https://github.com/pirateal/MatrixFlow/actions/runs/51893847116) | PASS |
| One deliberately dropped TCP data segment; retransmission observed | [#51894304110](https://github.com/pirateal/MatrixFlow/actions/runs/51894304110) | PASS |
| Eight simultaneous TCP flows (16 KiB each way per flow), plus a deliberately dropped data segment in both directions; byte hashes and retransmissions verified | [#51894556270](https://github.com/pirateal/MatrixFlow/actions/runs/51894556270) | PASS |
| Same-flow TCP out-of-order delivery at both endpoints; eight hash-verified streams completed | [#51896134017](https://github.com/pirateal/MatrixFlow/actions/runs/51896134017) | PASS |
| Same-flow TCP reordering with eight concurrent 64-KiB flows; hashes matched at both ends | [#51897383192](https://github.com/pirateal/MatrixFlow/actions/runs/51897383192) | Endpoint/gateway jobs PASS; overall run cancelled |

| Live UDP request/reply through separate Alice/Bob TUN interfaces | [#51894803379](https://github.com/pirateal/MatrixFlow/actions/runs/51894803379) | PASS |
| Eight-worker MFC1 logical mesh: 56 directed binary messages, 56 ACKs | [#51895482299](https://github.com/pirateal/MatrixFlow/actions/runs/51895482299) | PASS |
| Eight-worker MFC1 mesh rerun: 56 directed binary messages, 56 ACKs | [#51896115560](https://github.com/pirateal/MatrixFlow/actions/runs/51896115560) | PASS |
| Public HTTPS MFC1 two-user relay: 16 KiB binary payload hash-checked and recipient acknowledged | [#51896115535](https://github.com/pirateal/MatrixFlow/actions/runs/51896115535) | PASS |
| Public HTTPS relay rerun: 16-KiB binary payload, SHA-256 checked, recipient acknowledged | [#51897427317](https://github.com/pirateal/MatrixFlow/actions/runs/51897427317) | Alice, Bob and gateway PASS; cleanup PASS |
| Public two-user HTTPS relay: 16-KiB binary transfer, SHA-256 verified, recipient ACK | [#51897427317](https://github.com/pirateal/MatrixFlow/actions/runs/51897427317) | Alice/Bob/gateway PASS; cleanup completed |

### Eight-flow acceptance figures

- Eight concurrent independent TCP sockets.
- 16,384 application bytes per flow from Alice to Bob: 131,072 bytes.
- 16,384 application bytes per flow from Bob to Alice: 131,072 bytes.
- Total application traffic: 262,144 bytes (256 KiB).
- Every flow matched this SHA-256 digest at both endpoints:

`a1f259d4365ed4320c377ce26f5c8c56dcdc9a89e7b641bfd8eabfbbeac86654`

- The TCP handshake, data transfer, half-close/FIN and teardown completed.
- Gateway, Alice, Bob and rendezvous cleanup jobs passed.

### Controlled TCP loss recovery

The loss test drops the first inbound TCP data segment at the TUN receive boundary. The worker records its TCP sequence number, discards that packet, then requires a later packet with the same sequence number before declaring success.

- Run #51894304110: Bob dropped Alice's first segment; Alice retransmitted the same sequence; all eight streams passed.
- Run #51894556270: both Bob and Alice independently dropped the first inbound data segment in their respective directions; each observed retransmission; all eight streams passed with byte-exact and SHA-256 validation.

This is deterministic single-segment loss injection in both directions, not a test of arbitrary loss rates or congestion.

## 4. Current in-progress experiment

**TCP out-of-order delivery test:** the worker now has a `--reorder-first-two-tcp-data` option. It temporarily holds the first inbound TCP data packet, forwards the next packet first, then forwards the held packet. Both endpoints are configured to do this in the current test workflow.

The acceptance condition requires an explicit `MVTCP_TCP_REORDER_PASS` marker at both endpoints and all eight application streams to complete with matching hashes.

The first end-to-end reorder attempt, [#51895487480](https://github.com/pirateal/MatrixFlow/actions/runs/51895487480), completed eight TCP streams but is **not accepted as proof of same-flow TCP reordering**. Log inspection showed the first implementation could compare packets from different concurrent connections; one endpoint's logged sequence values came from different TCP flows. This exposed a test-harness flaw, not a failure of the TCP stack. The implementation now keys the held packet by the IPv4 source/destination pair plus TCP source/destination ports, forwards unrelated flows normally, and only marks success when a later segment from that exact same 4-tuple is delivered before the held segment. The workflow now requires `same_flow=true` in the marker.

The first attempt [#51894842829](https://github.com/pirateal/MatrixFlow/actions/runs/51894842829) also timed out before Alice started because the hosted runner remained queued. This was a runner-capacity/scheduling timeout, not a TCP reordering result. The stress server accept timeout was raised from 60 to 240 seconds, worker echo wait from 120 to 300 seconds, and workflow timeouts to 10 minutes for each endpoint and 12 minutes for the gateway. The workflow remains serialized by its concurrency group to avoid overlapping temporary relays.

The corrected same-flow test passed: [run #51896134017](https://github.com/pirateal/MatrixFlow/actions/runs/51896134017). Both Alice and Bob logged `MVTCP_TCP_REORDER_PASS ... same_flow=true`. The log records consecutive sequence numbers on the same IPv4/TCP 4-tuple at each endpoint. All eight 16 KiB streams completed with matching SHA-256 values; Alice, Bob, gateway and cleanup jobs all passed.

The earlier run #51895487480 remains explicitly excluded as proof because its first test implementation did not bind the two packets to the same connection. The corrected code now keys by IPv4 source/destination addresses and TCP source/destination ports, and the workflow grep requires `same_flow=true`.

## 5. Current larger-transfer experiment

The eight-flow payload was increased from 16 KiB to 64 KiB per connection and the test now reports elapsed time and application MiB/s. The first attempt, [run #51896396281](https://github.com/pirateal/MatrixFlow/actions/runs/51896396281), did not complete: Alice's subprocess hit the worker's 110-second client deadline while the relay was still moving TCP segments. It is not an accepted throughput result. The client deadline was raised to 240 seconds; the socket and server accept deadlines are 240 seconds, and the worker server wait is 300 seconds.

The larger-transfer test then passed: [run #51896747092](https://github.com/pirateal/MatrixFlow/actions/runs/51896747092). Eight concurrent connections each transferred 65,536 bytes in both directions (524,288 application bytes per direction). The Alice-side client measured 139.394 seconds and 0.004 MiB/s; Bob's server measured 140.740 seconds and 0.004 MiB/s. Both endpoints also passed the same-flow packet-reordering assertion and all eight SHA-256 checks. This is a measured baseline for the current HTTPS polling/mailbox transport, not a target performance figure. It demonstrates that the path is correct under a larger workload but that per-packet HTTP relay overhead is now the dominant optimization target.

## 6. MVB1 packet batching — verified

To reduce one-HTTP-request-per-IP-packet overhead, the MVTCP worker now batches multiple complete MVT1 frames inside one bounded MVB1 payload before sending it through MFC1.

- Batch frame magic: `MVB1`.
- Header: 4-byte magic plus 16-bit packet count.
- Entries: 32-bit length followed by the original MVT1 frame bytes.
- Limits: at most 32 packets per batch and 128 KiB per encoded batch.
- TUN reader enqueues packets; a dedicated sender thread flushes up to 32 packets or after a 5 ms collection window.
- Receiver validates each inner MVT1 frame, applies source/destination checks and writes packets to TUN, then ACKs the outer MFC1 batch once.
- The MFC1 mailbox remains bounded and authenticated; packet payloads are not converted to text/Base64.

Unit tests for the MVB1 codec and bounds passed in [run #51897427300](https://github.com/pirateal/MatrixFlow/actions/runs/51897427300): 16 network-controller and packet tests passed.

Live tests passed:
- [TCP batching run #51897383192](https://github.com/pirateal/MatrixFlow/actions/runs/51897383192): eight simultaneous 64 KiB TCP streams per direction, same-flow out-of-order delivery verified at Alice and Bob, all SHA-256 checks passed, all jobs and cleanup passed.
- [UDP batching run #51897383168](https://github.com/pirateal/MatrixFlow/actions/runs/51897383168): real TUN UDP request/reply passed through MFC1.

Measured TCP application throughput after batching:
- Alice: 524,288 bytes in 10.182 seconds = 0.049 MiB/s.
- Bob: 524,288 bytes in 11.185 seconds = 0.045 MiB/s.
- The pre-batching baseline [#51896747092](https://github.com/pirateal/MatrixFlow/actions/runs/51896747092) was approximately 0.004 MiB/s in each direction for the same 64 KiB × 8 workload.
- This is roughly an 11–12× measured improvement under the same hosted-runner relay test conditions. It remains a prototype benchmark, not a production throughput guarantee.

## 7. HTTP/1.1 persistent connection reuse — validated

The controller handler now speaks HTTP/1.1. Its JSON and binary responses already set explicit `Content-Length`, so the MFC1 agents can retain their HTTPS sockets across multiple requests instead of reconnecting for every poll/send/ACK. The local integration test asserts that the same socket object remains open across `connect`, `status` and `receive`.

- [Local CI run #51897675331](https://github.com/pirateal/MatrixFlow/actions/runs/51897675331): 29 tests passed, including `test_http11_connection_is_reused_across_agent_requests`.
- [Cross-runner TCP run #51897686928](https://github.com/pirateal/MatrixFlow/actions/runs/51897686928): eight 64 KiB flows passed with batching and same-flow reordering. Measured 0.037 MiB/s at Alice and 0.035 MiB/s at Bob.

The earlier batch-only run #51897383192 measured 0.049 and 0.045 MiB/s. This single persistent-connection run was slower, so **no throughput gain from keep-alive is claimed yet**; hosted-runner variance and relay scheduling may explain the difference. Keep-alive is functionally validated, but it needs repeated controlled benchmarks before attributing performance improvement.

## 8. Important implementation and test details

- Worker starts the privileged process with `sudo env MFC_TOKEN="$token" python -u ...` so the OIDC token survives `sudo`.
- The relay's in-memory mailbox is at-least-once delivery with ACK/retry. Message IDs provide idempotency for MFC1 sends/ACKs.
- The MFC1 relay uses temporary Cloudflare Quick Tunnels in hosted-runner tests. URLs are ephemeral and must not be treated as stable service endpoints.
- TCP stress server waits for all response payload and FIN packets to leave the TUN relay before the worker exits; this avoids a shutdown race that previously truncated responses.
- Relay queue depth for the TCP workflow is bounded at 128 messages.
- The MVTCP workflow checks TCP-specific pass markers; UDP and TCP tests must not be conflated.
- Documentation-only edits under this directory are excluded from the network workflows' push path filters so updating Markdown does not flood the Actions queue.

## 9. Known limitations — do not overclaim

1. **No durable relay mailbox.** Controller restart loses queued/in-flight messages. TCP connections are not promised to survive relay restart.
2. **Polling transport.** The current data plane is HTTPS polling/mailbox delivery, not a persistent high-throughput channel. Latency and throughput have not been characterized rigorously.
3. **No broad congestion/loss testing.** One controlled dropped segment per direction passed; random loss, burst loss, reordering, delay/jitter and congestion have not yet been validated.
4. **No production security review.** The test uses GitHub OIDC and ACLs, but end-to-end encryption, key rotation, hardened enrollment, durable audit and operational controls need further work.
5. **No general site routing or internet egress.** No LAN gateway, NAT, open proxy, DNS service, or unrestricted internet route is implemented.
6. **IPv4 only in the live TUN demonstration.** IPv6, ICMP acceptance, MTU/PMTU discovery and fragmentation policy need validation.
7. **Linux only.** Windows Wintun integration is not implemented.
8. **Ephemeral test infrastructure.** Hosted runners and Quick Tunnels are temporary and do not provide an always-on network.

## 10. Next engineering sequence

1. Finish and verify the current out-of-order delivery run. Inspect Alice/Bob logs for both reorder markers, all eight stream hashes, gateway pass and cleanup.
2. Add controlled per-packet delay/jitter and measure end-to-end latency. Keep delay bounded and deterministic.
3. Run longer transfers (1 MiB, then 10 MiB) and report application throughput, relay bytes, CPU and memory; retain hashes.
4. Test relay interruption explicitly. First document expected failure with in-memory queues; then prototype a durable mailbox or resumable session before claiming recovery.
5. Add controlled burst/random loss and measure retransmissions and completion time.
6. Add a third-node egress gateway only after routing and security policy are explicit: default-deny, destination/port allow-list, source-prefix validation, stateful return routing and NAT. Never create an open proxy.
7. Replace per-packet HTTPS polling with a persistent outbound TLS framed stream; evaluate QUIC only as a later transport option.
8. Add IPv6/ICMP/MTU and then Windows Wintun after the Linux data path is stable.

## 11. Reproduction

Open the GitHub Actions run links above and inspect the Alice, Bob and gateway logs. The dedicated TCP workflow can also be started manually from GitHub Actions:

`.github/workflows/matrixflow-mvtcp-cross-runner-tcp.yml`

The worker's TCP stress test runs four or eight concurrent flows according to `CONNECTIONS` in `mvtcp_tcp_stress.py`. Fault-injection flags are test-only and should be enabled only in isolated test namespaces.

Before changing the worker or workflow, preserve the pass markers and acceptance assertions. Update this log and the architecture document whenever a new test milestone is actually verified.


## 12. MFC1 ACK piggybacking and latest cross-runner regression

The receive loop now acknowledges the previous MFC1 mailbox frame on the next /v1/poll-binary request. This combines two operations into one HTTPS request and removes a separate ACK round trip per packet batch.

Implementation details:
- NetworkAgent.receive(wait_seconds, acknowledge_id=None) adds an optional ack query parameter.
- The controller applies that acknowledgement before polling for the next queued frame.
- The TUN worker remembers the most recently delivered message ID and passes it with its next poll.
- On worker shutdown, any final pending acknowledgement is sent explicitly.
- Duplicate ACK handling remains idempotent, and the existing standalone /v1/ack endpoint remains available for other clients.

Verification:
- [MFC1 self-test run #51897992238](https://github.com/pirateal/MatrixFlow/actions/runs/51897992238): 30 tests passed, including test_poll_acknowledges_previous_message_and_returns_next, real-agent send/receive/ACK and two-user binary exchange.
- [Cross-runner TCP run #51897992186](https://github.com/pirateal/MatrixFlow/actions/runs/51897992186): Alice, Bob, gateway and cleanup all passed. Eight concurrent streams transferred 524,288 bytes per direction (64 KiB × 8). All per-flow hashes passed; both endpoints emitted MVTCP_TCP_REORDER_PASS ... same_flow=true. Alice measured 0.035 MiB/s and Bob 0.031 MiB/s in this run.
- The measured rate is lower than some previous batching-only runs, so this change is accepted as a request-count/round-trip reduction, not yet as a measured throughput improvement.

The earlier reorder test limitation remains important: only runs with the same_flow=true marker are accepted as proof of TCP reordering. Runs with cancelled overall workflow status must be checked job-by-job before being described as successful.

## 13. Current state and next work after ACK piggybacking

Verified now:
- Real Linux TUN IPv4 UDP and TCP between two independent hosted runners.
- Eight simultaneous TCP streams with exact application payload and SHA-256 verification.
- Deliberate single-segment TCP loss and retransmission recovery in both directions.
- Same-flow out-of-order TCP segment delivery at both endpoints.
- Bounded MVT1-to-MVB1 packet batching.
- HTTP/1.1 keep-alive functionally tested.
- ACK of the previous relay message combined with the next poll, with a 30-test self-test and a live eight-flow TCP regression pass.

Next experiments:
1. Increase the per-flow payload to 256 KiB (2 MiB each direction across eight flows) and measure throughput after batching + ACK piggybacking.
2. Add deterministic, bounded per-packet delay/jitter injection and record whether all streams still complete.
3. Add a sustained 1 MiB-per-flow run only after the 256 KiB test has reliable timing margins.
4. Test controller restart explicitly; current in-memory queues are expected to lose in-flight frames. Do not claim session recovery until a durable/resumable design exists.
5. Keep the third-node egress gateway behind explicit routing and destination/port ACL design; do not expose general internet egress.


## 14. Eight-flow 256 KiB-per-flow sustained transfer — PASS

The TCP stress payload was increased from 64 KiB to 256 KiB per connection. The worker's response-drain condition was increased to require the complete 2 MiB response total and all eight FIN packets, with a longer bounded drain window.

[Cross-runner TCP run #51898321420](https://github.com/pirateal/MatrixFlow/actions/runs/51898321420) passed:
- Eight concurrent TCP connections.
- 262,144 bytes per connection in each direction.
- 2,097,152 application bytes (2 MiB) Alice → Bob.
- 2,097,152 application bytes (2 MiB) Bob → Alice.
- 4 MiB total application payload, excluding TCP/IP and relay overhead.
- All eight per-flow SHA-256 checks matched at both ends.
- Same-flow out-of-order segment delivery passed at Alice and Bob.
- Response drain observed 2,108,384 TCP payload bytes and all eight FIN packets at Bob; extra bytes are retransmission traffic, not duplicate application data.
- Alice client measured 39.750 seconds and 0.050 MiB/s.
- Bob server measured 34.827 seconds and 0.057 MiB/s.
- Alice, Bob, gateway and cleanup jobs all completed successfully.

This is a larger-workload correctness and throughput sample under the hosted-runner/HTTPS-relay topology. It does not establish production throughput or a controlled comparison against the earlier 64 KiB run; hosted-runner scheduling and network variance remain factors.

Next scale gate: raise the payload to 1 MiB per flow only after preserving the 256 KiB run as a reproducible known-good checkpoint. Continue to require eight flow hashes, both reorder markers, full response-drain byte count and all workflow jobs passing.


## 15. Eight-flow 1 MiB-per-flow sustained transfer — PASS

The stress payload was increased to 1 MiB per TCP connection, with the worker requiring the complete 8 MiB response total and all eight FIN packets before shutdown.

[Cross-runner TCP run #51898601363](https://github.com/pirateal/MatrixFlow/actions/runs/51898601363) passed:
- Eight concurrent TCP connections.
- 1,048,576 bytes per connection in each direction.
- 8,388,608 application bytes (8 MiB) Alice → Bob.
- 8,388,608 application bytes (8 MiB) Bob → Alice.
- 16 MiB total application payload, excluding TCP/IP and relay overhead.
- All eight per-flow SHA-256 checks passed at both endpoints.
- Same-flow out-of-order delivery passed at Alice and Bob.
- Bob drained 8,428,544 TCP payload bytes and all eight FIN packets; additional TCP transmissions are retransmission overhead, while application byte counts remained exact.
- Alice measured 128.215 seconds and 0.062 MiB/s.
- Bob measured 104.801 seconds and 0.076 MiB/s.
- Alice, Bob, gateway and cleanup jobs all completed successfully.

This confirms the batched HTTPS relay can complete a substantially longer concurrent workload without truncating streams. The Alice and Bob elapsed times are measured at different application boundaries and should not be interpreted as a direct one-way latency measurement. Rates remain prototype hosted-runner results.

Next experiment: retain the 1 MiB-per-flow workload and add small deterministic receive-edge delay/jitter at both TUN endpoints. The aim is to verify stream integrity under a controlled latency perturbation, not to claim a realistic WAN emulator.


## 16. Controlled TCP delay/jitter injection — 256 KiB PASS; 1 MiB attempt timed out

A test-only receive-edge impairment was added to the Linux TUN worker:
- --tcp-delay-ms adds a fixed delay to each inbound TCP data segment.
- --tcp-jitter-ms adds deterministic sequence-number-derived variation from 0 through the configured maximum.
- The TCP cross-runner workflow enables 1 ms base delay plus 0–2 ms deterministic jitter at both endpoints.
- The worker emits MVTCP_TCP_DELAY_PROFILE with the number of delayed packets and cumulative injected delay. The workflow requires this marker at both ends.

The first 1 MiB-per-flow attempt [#51899337994](https://github.com/pirateal/MatrixFlow/actions/runs/51899337994) did **not** pass: Alice's client timed out after 240 seconds while receiving the echoed streams, and Bob's server subsequently reached its 300-second subprocess timeout. The logs show 3,431 delayed data packets / 5,707 ms cumulative injected delay at Alice and 6,732 packets / 14,184 ms at Bob. This is a real failed stress result and must not be represented as successful 1 MiB delay tolerance.

The workload was reduced to 256 KiB per connection (2 MiB each direction across eight flows). [Run #51899986441](https://github.com/pirateal/MatrixFlow/actions/runs/51899986441) passed:
- Eight simultaneous TCP connections; 256 KiB per flow in each direction.
- 2 MiB Alice → Bob and 2 MiB Bob → Alice; all eight hashes matched.
- Same-flow out-of-order delivery passed at Alice and Bob.
- Alice: 130.288 seconds, 0.015 MiB/s; delay profile 1,712 packets / 3,428 ms.
- Bob: 106.766 seconds, 0.019 MiB/s; delay profile 1,693 packets / 2,842 ms.
- Bob drained 2,127,104 TCP payload bytes and all eight FIN packets.
- Alice, Bob, gateway and cleanup all passed.

**Interpretation caveat:** the current injector sleeps synchronously inside the relay receive thread. It therefore creates head-of-line blocking in addition to adding per-segment delay. The throughput reduction is not a clean model of independent WAN latency/jitter. The test proves that this particular bounded receive-side delay pattern still allows 256 KiB × 8 TCP streams to complete; it does not yet prove general network jitter tolerance. A follow-up should move delayed packet release to a scheduled queue so the HTTPS poller can continue receiving while individual packets wait for their due time. Preserve the failed 1 MiB run as a known boundary.


## 17. Non-blocking deterministic delay scheduler — PASS

The first delay injector used time.sleep() in the relay receive thread. That correctly applied delay but blocked the receiver from polling/decoding further batches; the 1 MiB attempt timed out and the 256 KiB run slowed substantially. The implementation has now been changed to a bounded scheduled-delivery queue:

- The relay receive thread computes each packet's deterministic due time and enqueues it in a heap ordered by due time and insertion sequence.
- A separate TUN delivery thread releases packets when due; the HTTPS poller can continue receiving while packets wait.
- The queue is bounded at 4,096 packets.
- Explicit same-flow reorder pairs receive the same base delay and retain their deliberate second-then-first insertion order.
- Shutdown first stops and joins the relay receiver, then signals the delay scheduler to drain all queued packets before closing the TUN/agents.
- The worker reports scheduled count, delivered count and cumulative configured delay.

[Cross-runner TCP run #51900544871](https://github.com/pirateal/MatrixFlow/actions/runs/51900544871) passed with 1 ms base delay plus 0–2 ms deterministic jitter at both endpoints:
- Eight concurrent TCP connections, 256 KiB per flow each direction.
- 2 MiB application data each way; all eight hashes matched.
- Same-flow out-of-order delivery passed at both endpoints.
- Alice: 39.597 seconds, 0.051 MiB/s; 1,697 delayed packets, all 1,697 delivered, 4,451 ms cumulative delay.
- Bob: 35.514 seconds, 0.056 MiB/s; 1,708 delayed packets, all 1,708 delivered, 3,097 ms cumulative delay.
- Bob drained 2,108,384 TCP payload bytes and all eight FIN packets.
- Alice, Bob, gateway and cleanup passed.
- The self-test workflow compiled the updated controller/agent/test modules and passed.

This is a much cleaner result than the previous synchronous-delay run (#51899986441), which measured only 0.015/0.019 MiB/s and blocked the receive loop. The scheduled queue improved the measured rates to 0.051/0.056 MiB/s under the same 256 KiB workload and configured delay. Treat this as a successful implementation comparison, but still only a hosted-runner test sample—not a calibrated WAN emulator or production benchmark.

The earlier 1 MiB synchronous-delay attempt (#51899337994) remains a failed run. The next test should repeat the 1 MiB-per-flow workload using the non-blocking scheduler. Only claim delay tolerance if all eight streams, hashes, reorder markers, scheduled/delivered counters, response drain and workflow cleanup pass.


## 18. Eight-flow 1 MiB streams with scheduled delay/jitter — PASS

The 1 MiB-per-flow test was repeated after replacing the blocking sleep with the bounded scheduled-delivery queue.

[Cross-runner TCP run #51900822529](https://github.com/pirateal/MatrixFlow/actions/runs/51900822529) passed with 1 ms base delay plus 0–2 ms deterministic jitter at both endpoints:
- Eight concurrent connections; 1 MiB per flow each direction.
- 8 MiB Alice → Bob and 8 MiB Bob → Alice; 16 MiB total application data.
- All eight per-flow SHA-256 checks passed.
- Same-flow reordering passed at both endpoints.
- Alice: 163.582 seconds, 0.049 MiB/s; 6,757 delayed packets scheduled and all 6,757 delivered; 12,348 ms cumulative configured delay.
- Bob: 140.129 seconds, 0.057 MiB/s; 6,753 delayed packets scheduled and all 6,753 delivered; 12,618 ms cumulative configured delay.
- Bob drained 8,424,800 TCP payload bytes and all eight FIN packets.
- Alice, Bob, gateway and cleanup passed.

This is the key confirmation that the scheduled queue fixed the previous 1 MiB delay-test timeout. The earlier synchronous-delay attempt (#51899337994) remains a failed test and is not overwritten by this success; it documents why the non-blocking scheduler was needed.

The scheduler test is still deterministic receive-edge delay, not a complete WAN emulator. It adds per-packet release timing but does not yet model bandwidth caps, independent link queues, random loss distributions, or correlated congestion.

## 18. Point-to-point regression after restricted-egress worker changes — PASS

Run [#51901812943](https://github.com/pirateal/MatrixFlow/actions/runs/51901812943) exercised the existing point-to-point TCP path using the worker revision that introduced the opt-in egress mode. The egress mode was not enabled; the normal --transport tcp path remained unchanged.

- Eight concurrent TCP connections transferred 1 MiB per flow in each direction (8 MiB Alice → Bob and 8 MiB Bob → Alice).
- All eight per-flow SHA-256 values matched.
- Both endpoints emitted MVTCP_TCP_REORDER_PASS ... same_flow=true.
- Alice and Bob each deliberately dropped one inbound TCP data segment and observed retransmission; both emitted MVTCP_TCP_LOSS_RECOVERY_PASS.
- Bob completed the full response drain: 8,424,800 TCP payload bytes and eight FIN packets.
- Alice and Bob both emitted MVTCP_CROSS_RUNNER_TCP=PASS.
- Alice, Bob, and cleanup jobs all completed successfully.

Measured rates for this sample were approximately 0.045 MiB/s at both endpoints. This is a regression/correctness run for the existing point-to-point transport, not a performance comparison against the earlier scheduled-delay test.

## 19. Restricted single-destination outbound HTTPS through Bob — PASS

The first live gateway attempt exposed a missing `pathlib.Path` import in the egress worker's readiness-file path. The gateway itself had been created successfully, reported the default-deny policy, and cleaned up, but Bob exited before publishing readiness. The import was fixed in commit [b24edb3](https://github.com/pirateal/MatrixFlow/commit/b24edb3bd72f3e43ab3b61ebfc37bc248d6eabc8).

The corrected integration run [#51902865751](https://github.com/pirateal/MatrixFlow/actions/runs/51902865751) passed end to end:
- Python compile and all 14 packet-policy unit tests passed.
- Bob created the dedicated veth/NAT gateway for the single approved IPv4 destination `1.1.1.1:443` and logged `MVTCP_EGRESS_POLICY=DEFAULT_DENY`.
- Alice connected through the MVTCP relay/TUN path and completed the HTTPS request to `https://one.one.one.one/cdn-cgi/trace`; the client logged `MVTCP_EGRESS_HTTP_PASS status=200` with a 220-byte response.
- Alice logged 17 outbound packets and 11 return packets; Bob observed 17 forwarded and 18 returned packets. The endpoint packet profile logs showed traffic traversed the overlay in both directions.
- Bob logged `MVTCP_EGRESS_GATEWAY_PASS` and `MVTCP_EGRESS_GATEWAY_CLEANUP=PASS`. The relay, Bob, Alice, and cleanup jobs all completed successfully.

This validates one allowlisted HTTPS destination/port through the restricted test gateway on separate GitHub-hosted runners. It does not imply unrestricted Internet egress, arbitrary destinations, production VPN behavior, or a durable gateway service. Keep the default-deny policy and target allowlist as the active design.

## 20. Cloudflare Quick Tunnel 530 recovery and agent diagnostics — fix committed, CI pending

Run [#51903616700](https://github.com/pirateal/MatrixFlow/actions/runs/51903616700) had a transient bootstrap failure on Bob's second HTTPS agent connection. The first `/v1/connect` passed, while the second received HTTP 530 from the temporary `trycloudflare.com` endpoint. Bob exited before creating its TUN endpoint; Alice and the gateway then failed while waiting for Bob. This is not evidence of a TUN packet-forwarding defect.

The same two-agent connection path passed on the earlier run [#51902865834](https://github.com/pirateal/MatrixFlow/actions/runs/51902865834): both Bob's sender/receiver connections and Alice's sender/receiver connections logged `MVTCP_AGENT_CONNECT_PASS`, and both endpoints completed the cross-runner TUN/UDP exchange.

The old `NetworkAgent.request()` made four attempts with only 0.25s, 0.5s and 1.0s backoff (about 1.75s of retry delay). Commit [1b631a2](https://github.com/pirateal/MatrixFlow/commit/1b631a22aa1ade2920f1eb657a5ff3c74a64476d) now:
- retries transient Cloudflare/HTTP 5xx statuses including 530 and transport errors for up to eight attempts, with capped exponential backoff (about 19.5s total delay);
- emits `MFC_HTTP_RETRY` markers showing status/error, endpoint path, attempt and delay;
- includes a bounded response-body preview when an edge response is not JSON; and
- adds regression tests for recovery from 530 then 503 and for non-JSON error diagnostics.

The protocol test run [#51904286394](https://github.com/pirateal/MatrixFlow/actions/runs/51904286394) has now passed: Python compile succeeded and all 32 tests completed `OK`. The new `test_agent_retries_transient_cloudflare_530` exercised 530, then 503, then 200; `test_invalid_json_error_includes_bounded_response_preview` also passed. The cross-runner TUN retest [#51904286421](https://github.com/pirateal/MatrixFlow/actions/runs/51904286421) remains queued. Thus the retry logic is unit/integration-test verified locally against a scripted transport, but the live cross-runner tunnel recovery is not yet verified.

Separate observation: the concurrent two-user relay run [#51903616787](https://github.com/pirateal/MatrixFlow/actions/runs/51903616787) showed Alice's binary send passed while Bob timed out waiting to receive it. That is a distinct mailbox/polling symptom; this log does not attribute it to HTTP 530 without evidence. The prior successful two-user/16KiB NAT exchange and MVTCP TCP tests remain valid.
