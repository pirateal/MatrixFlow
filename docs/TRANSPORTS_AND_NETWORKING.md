# Transport and Network Classification

## Selection order

MatrixFlow may prefer the best verified available path, but eligibility must be established by an actual probe.

| Class | Required proof | Use |
|---|---|---|
| RDMA/RoCE | Userspace verbs opens the device, active port and usable GID, a reachable peer, and successful RDMA WRITE/READ with measured result | Compatible controlled high-performance private fabrics |
| Direct TCP | A remote worker connects to the listener and completes authenticated framed payload/checksum exchange | Reachable LAN/private network or public endpoints |
| Direct QUIC | Authenticated peer session and verified bidirectional payload exchange | Future UDP-capable peer path |
| Authenticated relay | Both peers connect outbound; relay forwards framed payloads; both directions verify exact bytes and digest | Isolated/NAT-restricted runners |
| GitHub Artifacts | Independent jobs publish, discover, download and verify run-scoped artifacts | Staged control-plane and bulk handoff, not live streaming |

## Critical distinctions

- A visible RDMA device does not prove usable peer RDMA.
- An HTTPS/Cloudflare control tunnel used to publish an endpoint does not carry a direct TCP or RDMA payload.
- TCP forwarded by Pinggy or another reverse relay is relayed TCP, not direct peer TCP.
- HTTPS relay performance is not raw NIC throughput.
- GitHub Artifact exchange is store-and-forward and includes orchestration latency.
- A green diagnostic job can mean that an expected network limitation was detected; inspect its result markers before calling it a transport pass.

## Security baseline

Use a per-run random secret, bind every transfer to peer IDs, run nonce, transfer ID and expiry, enforce size limits and bounded queues, reject duplicate/replayed work, and redact secrets and private endpoint details. Use TLS for control and application payloads unless a separate trusted encrypted tunnel protects them.

Never expose unauthenticated remote execution or a public general-purpose file server on a runner.
