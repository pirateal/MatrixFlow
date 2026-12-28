# MatrixFlow cross-architecture HTTPS data plane

## Purpose
Move beyond the GitHub issue-comment control plane and measure application payload exchange between separate hosted runner VMs. This prototype uses a temporary Cloudflare Quick Tunnel as an HTTPS ingress path.

## Topology
- Ubuntu x86-64 runner hosts a small HTTP echo service bound to loopback.
- cloudflared creates a temporary outbound tunnel to that service.
- The server publishes only the temporary public endpoint and workflow run ID to issue #526.
- Ubuntu ARM64 runner discovers the endpoint and sends binary payloads using its own short-lived repository-scoped GitHub Actions token.
- The client presents a short-lived GitHub Actions OIDC identity token. The server validates its signature using GitHub's published JWKS and checks the audience, repository, workflow ref, and exact workflow run ID before accepting the request. The server checks payload length and SHA-256, then echoes the exact bytes.
- The client verifies the returned bytes and records latency and throughput.

## Measurements
Payload sizes: 1 KiB, 64 KiB, 256 KiB and 1 MiB; three repetitions per size. Record median and p95 request latency, median MiB/s, and SHA-256 integrity.

Timing includes HTTPS, Cloudflare ingress/relay, server processing, and response transfer. It is not raw NIC or direct peer RTT. The server validates each unique GitHub token once per process and caches only its SHA-256 fingerprint for the short test lifetime.

## Security boundaries
- The temporary tunnel URL is public and ephemeral; it is not an authentication credential.
- Every /echo request must carry a valid short-lived GitHub Actions OIDC token. The server verifies GitHub's RS256 signature and requires the expected repository, workflow file, branch, audience, and same workflow run ID.
- OIDC tokens travel only in the HTTPS Authorization header and are never written to issue comments or benchmark artifacts. The regular GitHub API token is used only for release metadata and issue-comment coordination.
- Payloads are capped at 1 MiB and must match the declared SHA-256 digest.
- Only synthetic generated data is sent.
- The server binds to loopback; cloudflared is the only ingress path.
- The tunnel and server are terminated at job completion.

This validates a centrally relayed application data plane. It does not prove direct runner-to-runner TCP, UDP, RDMA, or QUIC connectivity. A later experiment can compare WebSocket/QUIC and investigate direct peer paths separately.

## Known limitations
- Quick Tunnel is a temporary Cloudflare-managed relay path; URL and route characteristics may vary.
- The initial benchmark uses one x64 server and one ARM64 client, not a full seven-node mesh.
- GitHub Actions VMs are ephemeral and each new job cycle gets a fresh allocation.
