# MatrixFlow Five-Node Pinggy TCP Fabric — Verified Result

Date: 2026-12-28
Branch: `matrixflow-cache-hunter-v1`
Initial MFC1 mesh run: https://github.com/pirateal/MatrixFlow/actions/runs/52203306064
Persistent-session retest: https://github.com/pirateal/MatrixFlow/actions/runs/52203461539
Workflow: `.github/workflows/matrixflow-pinggy-two-node.yml`
Implementation: `experiments/github_native_fabric/pinggy_two_node_probe.py` using `experiments/network_controller/protocol.py`

## Result

Five independent GitHub-hosted Linux runners established temporary Pinggy TCP tunnels and exchanged raw binary application payloads through the public TCP endpoints.

| Measure | Result |
|---|---:|
| Independent workers | 5 |
| Directed peer links attempted | 20 |
| Directed peer links passed | 20 |
| Failed links | 0 |
| Binary payload per directed link | 16,384 bytes |
| Total binary payload delivered | 327,680 bytes (320 KiB) |
| Payload integrity | SHA-256 checked at receiver and in ACK |
| Endpoint cleanup | All five jobs passed |

Every worker connected to each of the other four workers. Each sender transmitted a native MatrixFlow MFC1 frame (`MFC1` magic, network-order header length, JSON metadata, and unchanged raw binary payload) followed by a native MFC1 acknowledgement frame. The receiver used the existing `decode_frame` implementation, which checks the frame structure, payload length and SHA-256 digest. The receiver returned an MFC1 ACK containing the peer identity, message ID, nonce, accepted byte count and verified payload digest. The sender accepted the edge only when the ACK and all integrity fields matched.

## Measured connection + transfer + ACK elapsed time

The elapsed time includes connection establishment through Pinggy, transfer of the 16 KiB payload, and receipt of the verification acknowledgement. It is not a pure network RTT measurement.

- Mean across 20 directed links: 303.0 ms
- Minimum: 41.1 ms
- Maximum: 562.5 ms

## Architecture

Each worker runs a local MatrixFlow TCP service bound to loopback. The service now uses the repository's existing MFC1 codec directly, rather than a parallel custom test protocol. Each worker independently opens an outbound SSH reverse tunnel to Pinggy. The temporary public TCP hostname and port are published as short-lived workflow artifacts for peer discovery. Peers connect to those public endpoints; Pinggy forwards the TCP byte stream through the worker's outbound tunnel to its local service.

The tunnel remains alive until every worker has published its peer-test results. This barrier prevents an early-finishing worker from closing its endpoint while another worker is still attempting connections.

Pinggy is acting as the NAT/firewall traversal and TCP forwarding layer. MatrixFlow owns the worker identity, peer discovery exchange, binary test framing, payload validation and acknowledgement checks.


## Persistent MFC1 sessions — verified

The follow-up [workflow run #52203461539](https://github.com/pirateal/MatrixFlow/actions/runs/52203461539) retained one TCP socket for each directed peer session and sent four sequential MFC1 DATA frames on that same socket. The receiver returned an MFC1 ACK after each frame, and the sender verified the message ID, nonce, sender/recipient identities, accepted byte count and SHA-256 digest before sending the next frame.

| Measure | Result |
|---|---:|
| Workers | 5 |
| Directed persistent sessions | 20 of 20 passed |
| MFC1 DATA messages | 80 |
| MFC1 acknowledgements | 80 |
| Payload per message | 16,384 bytes |
| Total verified payload | 1,310,720 bytes (1.25 MiB) |
| Session elapsed mean | 1,006 ms per four-message session |
| Session elapsed range | 320–2,978 ms |

This proves that the service can keep a TCP connection open and exchange multiple consecutive MatrixFlow frames with each peer, not merely complete a one-shot connection. The timing includes tunnel connection, four DATA/ACK exchanges and relay overhead; it is not a pure RTT measurement.

## What this proves — and what it does not

This validates live, bidirectional, application-level TCP communication between five isolated runner environments using MatrixFlow's existing MFC1 framing, with exact binary payload integrity and MFC1 acknowledgements. All five jobs also passed the Python compile check for the MFC1 codec and mesh probe. It is a much stronger result than GitHub artifact store-and-forward.

It does not yet prove a transparent IP overlay, MVTCP/TUN integration over Pinggy, RDMA, persistent worker identities, production authentication, or production-grade end-to-end encryption. The endpoints are temporary public TCP addresses and the test payloads are non-sensitive diagnostic data.

## Current status and next communication milestone

**Completed:** five-runner full-mesh TCP reachability through Pinggy; native MFC1 framing; per-message integrity-checked acknowledgements; and persistent peer sessions carrying multiple sequential DATA/ACK exchanges. The persistent-session run is the current baseline: 20/20 directed sessions, 80/80 DATA messages acknowledged, and 1.25 MiB verified.

**Next, in order:**

1. Add a bounded disconnect/reconnect test to a persistent MFC1 session. Deliberately close a peer socket, reconnect through the published endpoint, revalidate peer identity, and verify delivery/acknowledgement without silently losing or duplicating a message. Record the recovery outcome and timings.
2. Run a small, bounded repeated-message stress test on the same five-worker maximum. Keep payload sizes and message counts controlled; do not launch a broad runner sweep.
3. Encapsulate existing MVTCP/IP packet structures over the proven MFC1 TCP transport. Reuse the repository's existing `ip_packet.py`, `OverlayRouter` and tests after checking their current branch/path and compatibility. Verify packet boundaries, routing, hop-limit/source validation and payload integrity end to end.
4. Consider Linux TUN integration only after MVTCP-over-MFC1 packet transport passes.

Do not replace the previously validated MFC1 reverse-controller or MVTCP implementation. Keep Pinggy's role explicit: it supplies public TCP forwarding through an outbound reverse SSH tunnel. This is live TCP stream transport, not direct private-IP connectivity, transparent IP networking, or RDMA/RoCE. Measure and report those capabilities separately.
