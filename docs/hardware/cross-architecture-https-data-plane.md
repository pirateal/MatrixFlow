# MatrixFlow cross-architecture HTTPS data plane

## Purpose

Move beyond the GitHub issue-comment control plane and measure application payload exchange between separate hosted runner VMs. This prototype uses a temporary Cloudflare Quick Tunnel as an HTTPS ingress path.

## Topology

- Ubuntu x86-64 runner hosts a small HTTP echo service bound to loopback.
- `cloudflared` creates a temporary outbound tunnel to that service.
- The server publishes only the temporary public endpoint and workflow run ID to issue #526.
- Ubuntu ARM64 runner discovers the endpoint and sends binary payloads using its own short-lived repository-scoped GitHub Actions token.
- The client presents a short-lived GitHub Actions OIDC identity token. The server validates its RS256 signature using GitHub's published JWKS and checks the issuer, audience, repository, exact workflow ref, and exact workflow run ID before accepting the request.
- The server checks payload length and SHA-256, then echoes the exact bytes.
- The client verifies the returned bytes and records latency and throughput.

## Benchmark method

Payload sizes: 1 KiB, 64 KiB, 256 KiB and 1 MiB; three measured repetitions per size.

The benchmark now uses one persistent HTTP/1.1 connection over a single TLS session. It records DNS/TCP/TLS connection setup separately, sends one warm-up echo request to initialise the tunnel and force OIDC verification, then records three authenticated request/echo round trips per payload size. Each sample includes client request transmission, server processing, echo transmission and client response reading, but excludes the initial connection setup and warm-up.

Reported payload throughput is useful payload bytes divided by request/echo round-trip time. It is not aggregate bidirectional wire throughput, raw NIC throughput, or direct peer RTT. Keep-alive results must be compared with earlier per-request connection results as a different measurement method.


## First persistent-connection sample — 2026-12-28

Run [#52222459886](https://github.com/pirateal/MatrixFlow/actions/runs/52222459886) used an Ubuntu ARM64 client and Ubuntu x86-64 relay over one persistent HTTP/1.1 TLS connection.

| Payload | Median request/echo round trip | Median useful payload throughput |
| ---: | ---: | ---: |
| 1 KiB | 56.3 ms | 0.017 MiB/s |
| 64 KiB | 70.9 ms | 0.88 MiB/s |
| 256 KiB | 126.1 ms | 1.98 MiB/s |
| 1 MiB | 146.2 ms | 6.84 MiB/s |

The client recorded 42.4 ms for initial DNS/TCP/TLS setup and 386.7 ms for the separate warm-up request. All 12 measured payload echoes passed exact-byte and SHA-256 verification.

This is one tunnel route and three repetitions per size. With only three samples, the reported p95 is effectively the largest sample and is only an early indicator. The 1 MiB result is a useful payload-bytes/request-round-trip figure, not aggregate wire throughput, raw NIC capacity, or direct peer RTT. Compare later transport implementations using the same persistent-connection method and more repetitions.

The raw JSON benchmark is retained as an Actions artifact on the workflow run. This measurement uses the newer persistent-session method and should not be treated as directly comparable to the earlier per-request-connection figures.

## Security boundaries

- The temporary tunnel URL is public and ephemeral; it is not an authentication credential. The client accepts discovery comments only from `github-actions[bot]`, only for its exact run ID, and only when the URL is HTTPS on a `*.trycloudflare.com` hostname. This prevents a forged public issue comment from redirecting the OIDC bearer token to an arbitrary endpoint.
- Every `/echo` request must carry a valid short-lived GitHub Actions OIDC token. The server verifies its RS256 signature and requires the expected issuer, audience, repository, workflow file, branch, and same workflow run ID.
- The server job has only `contents: read` and `issues: write`; the client job has `contents: read`, `issues: read`, and `id-token: write`. The client does not receive issue-write permission, and the server does not receive OIDC-token minting permission.
- OIDC tokens travel only in the HTTPS Authorization header and are never written to issue comments or benchmark artifacts. The server caches a verified token only until its signed `exp` time. The regular GitHub API token is used only for release metadata and issue-comment coordination.
- Payloads are capped at 1 MiB and must match the declared SHA-256 digest.
- Only synthetic generated data is sent.
- The server binds to loopback; `cloudflared` is the only ingress path.
- The relay polls the same workflow run for the ARM64 client job and shuts down immediately after the client finishes uploading its artifact; a bounded timeout handles a stalled or missing client. The tunnel and server are terminated at job completion. The cloudflared output reader is isolated in a daemon thread so a quiet pipe cannot block the startup deadline.

This validates a centrally relayed application data plane. It does not prove direct runner-to-runner TCP, UDP, RDMA, or QUIC connectivity. WebSocket/QUIC comparison and direct peer paths remain separate experiments.

## Known limitations

- Quick Tunnel is a temporary Cloudflare-managed relay path; URL and route characteristics may vary.
- The initial benchmark uses one x64 server and one ARM64 client, not a full seven-node mesh.
- GitHub Actions VMs are ephemeral and each new job cycle gets a fresh allocation.
- Only three measured repetitions per size are collected; p95 is therefore a coarse early indicator, not a production-grade tail-latency estimate.


## MatrixFlow FP4 lattice batching experiment

The next transport experiment sends groups of small FP4 lattice tiles in one authenticated HTTPS request instead of one request per tile. The first synthetic workload is deliberately deterministic: 32 independent 8x8 tiles, each containing two FP4 input planes. The x64 relay computes elementwise FP4 addition modulo 16 and returns one packed result frame. This is a reference transport kernel, not yet a claim about a production MatrixFlow neural operator or SIMD acceleration.

### Binary frame v1

- 72-byte batch header: magic, version, request/result flags, header size, 128-bit batch ID, 64-bit sequence, tile count, payload length, and SHA-256 digest.
- Header digest is calculated over the header with its digest field zeroed plus the complete payload. This protects the tile metadata and sequence as well as the payload.
- Each tile has a 12-byte record header containing tile ID, rows, columns, and operation code.
- FP4 values are packed two per byte, high nibble first. The unused low nibble for odd-sized tiles must be zero.
- Request tiles contain left and right FP4 planes; result tiles contain one output plane.
- Decoder rejects unknown versions/operations, duplicate tile IDs, dimension mismatches, invalid nibbles, length errors, corrupt checksums, excess tiles, and frames over 1 MiB.

### Comparison method

The client reuses one already established TLS connection for both cases. It sends the same 32 tiles either as 32 separately framed requests or as one combined frame, repeats the comparison three times, verifies every returned tile, and records wall time, request count, application-frame bytes, FP4 additions per second, and batching speedup. It alternates which method runs first to reduce ordering bias.

The application-byte metric includes request and response frame bodies, but excludes HTTP headers, TLS records, and Cloudflare tunnel overhead. The timing includes client encode/decode work, request/response transfer, and server reference-kernel processing. Connection setup and the initial OIDC warm-up are excluded. This is a same-connection comparison, not a raw network bandwidth test.

The expected architectural benefit is fewer round trips and less repeated batch-header overhead. Batching does not reduce the number of FP4 arithmetic operations. Later experiments can compare larger lattice groups, packed residuals, compression, and actual MatrixFlow tensor operators after this baseline is repeatable.


Tunnel endpoint publication can precede public DNS propagation. The client therefore retries only initial DNS/TCP connection setup with bounded backoff (up to ten attempts); certificate/protocol errors still fail immediately. Connection setup duration, retry count and backoff wait are reported separately from steady-state request measurements. If the retry budget is exhausted, the test fails rather than counting startup waiting as transfer latency.
