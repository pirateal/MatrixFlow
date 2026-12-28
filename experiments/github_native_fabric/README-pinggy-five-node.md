# MatrixFlow Five-Node Pinggy TCP Fabric — Verified Result

Date: 2026-12-28
Branch: `matrixflow-cache-hunter-v1`
Workflow run: https://github.com/pirateal/MatrixFlow/actions/runs/52203125119
Workflow: `.github/workflows/matrixflow-pinggy-two-node.yml`
Implementation: `experiments/github_native_fabric/pinggy_two_node_probe.py`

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

Every worker connected to each of the other four workers. Each sender transmitted a run-scoped header followed by 16 KiB of raw binary data. The receiver read the complete payload, checked its length and SHA-256 digest, and returned an acknowledgement containing the verified byte count and digest. The sender accepted the edge only when the peer identity, nonce, payload length and SHA-256 all matched.

## Measured connection + transfer + ACK elapsed time

The elapsed time includes connection establishment through Pinggy, transfer of the 16 KiB payload, and receipt of the verification acknowledgement. It is not a pure network RTT measurement.

- Mean across 20 directed links: 331.3 ms
- Minimum: 207.4 ms
- Maximum: 518.4 ms

## Architecture

Each worker runs a local MatrixFlow TCP service bound to loopback. Each worker independently opens an outbound SSH reverse tunnel to Pinggy. The temporary public TCP hostname and port are published as short-lived workflow artifacts for peer discovery. Peers connect to those public endpoints; Pinggy forwards the TCP byte stream through the worker's outbound tunnel to its local service.

The tunnel remains alive until every worker has published its peer-test results. This barrier prevents an early-finishing worker from closing its endpoint while another worker is still attempting connections.

Pinggy is acting as the NAT/firewall traversal and TCP forwarding layer. MatrixFlow owns the worker identity, peer discovery exchange, binary test framing, payload validation and acknowledgement checks.

## What this proves — and what it does not

This validates live, bidirectional, application-level TCP communication between five isolated runner environments, with exact binary payload integrity. It is a much stronger result than GitHub artifact store-and-forward.

It does not yet prove a transparent IP overlay, MVTCP/TUN integration over Pinggy, RDMA, persistent worker identities, production authentication, or production-grade end-to-end encryption. The endpoints are temporary public TCP addresses and the test payloads are non-sensitive diagnostic data.

## Next communication milestone

Reuse the existing MatrixFlow MFC1/MVTCP identity and packet layers above this working TCP transport. First keep the five-node TCP fabric stable; then exercise persistent streams, reconnects, larger payloads and MatrixFlow packet framing. Do not replace the previously validated MFC1 reverse-controller or MVTCP implementation.
