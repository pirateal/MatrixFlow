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


## Second persistent-connection sample — 2026-12-28

Run [#52223097220](https://github.com/pirateal/MatrixFlow/actions/runs/52223097220) completed successfully on an Ubuntu ARM64 client and Ubuntu x86-64 relay. The client recorded eight bounded startup retries while the temporary tunnel hostname propagated; the initial DNS/TCP/TLS connection setup was 16.51 seconds in total, including 16 seconds of retry wait. This time is reported separately and excluded from the steady-state payload and FP4 lattice measurements.

| Payload | Median request/echo round trip | Median useful payload throughput |
| ---: | ---: | ---: |
| 1 KiB | 66.9 ms | 0.015 MiB/s |
| 64 KiB | 46.0 ms | 1.36 MiB/s |
| 256 KiB | 80.1 ms | 3.12 MiB/s |
| 1 MiB | 59.9 ms | 16.69 MiB/s |

All payload echoes passed exact-byte and SHA-256 verification. This is a second route sample, not evidence of a guaranteed 16.69 MiB/s service rate. The difference from the first sample illustrates why route-specific results and setup delays must be retained separately.

## First FP4 lattice-batching result — run #52223097220

The same successful run also compared a 32-tile workload: 32 independent 8×8 tiles, 64 FP4 nodes per tile, and 2,048 modulo-16 additions per repetition. Both methods used the same already established TLS connection. Each method was timed from before frame encoding through request/response transfer and result decoding/verification.

| Metric | 32 individual tile requests | One combined batch |
| --- | ---: | ---: |
| Requests per repetition | 32 | 1 |
| Median wall time | 2.165 s | 69.5 ms |
| Median FP4 additions/s (end-to-end) | 946 | 29,457 |
| Request + response application-frame bytes | 8,448 B | 3,984 B |

Across three alternating-order repetitions, the median combined-batch speedup was **31.25×** and application-frame body bytes fell **52.84%**. Every returned tile passed exact-value checks and the batch-frame SHA-256 verification.

This is a transport and batching result, not a 31× arithmetic-kernel acceleration. Each method performs the same 2,048 modulo-16 additions; the benefit comes mainly from reducing 32 request/response round trips to one and avoiding repeated per-frame headers. The measured additions/s include frame encoding/decoding, network round trips, and server reference-kernel processing; they are not raw CPU arithmetic throughput or a claim about MatrixFlow NPU performance. There were only three repetitions on one temporary Cloudflare route, so repeat with more samples and alternate routes before treating the ratio as stable.

The server and client jobs both completed successfully in run #52223097220. The x86-64 server log confirms it detected the ARM64 client job's successful completion and shut down the temporary relay. The workflow artifact contains both the full tunnel benchmark and the dedicated FP4 batch report.

## Security boundaries

- The temporary tunnel URL is public and ephemeral; it is not an authentication credential. The client accepts discovery comments only from `github-actions[bot]`, only for its exact run ID, and only when the URL is HTTPS on a `*.trycloudflare.com` hostname. This prevents a forged public issue comment from redirecting the OIDC bearer token to an arbitrary endpoint.
- Every `/echo` request must carry a valid short-lived GitHub Actions OIDC token. The server verifies its RS256 signature and requires the expected issuer, audience, repository, workflow file, branch, and same workflow run ID.
- The server job has only `actions: read`, `contents: read`, and `issues: write`; the client job has `contents: read`, `issues: read`, and `id-token: write`. The client does not receive issue-write permission, and the server does not receive OIDC-token minting permission.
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

The client reuses one already established TLS connection for both cases. It sweeps 1, 8, 32 and 128 tiles. For each size it sends the same work either as one request per tile or as one combined frame, repeats the comparison three times, verifies every returned tile, and records wall time, request count, application-frame bytes, FP4 additions per second, and batching speedup. It alternates which method runs first to reduce ordering bias.

The application-byte metric includes request and response frame bodies, but excludes HTTP headers, TLS records, and Cloudflare tunnel overhead. The timing includes client encode/decode work, request/response transfer, and server reference-kernel processing. Connection setup and the initial OIDC warm-up are excluded. This is a same-connection comparison, not a raw network bandwidth test.

The expected architectural benefit is fewer round trips and less repeated batch-header overhead. Batching does not reduce the number of FP4 arithmetic operations. Later experiments can compare larger lattice groups, packed residuals, compression, and actual MatrixFlow tensor operators after this baseline is repeatable.


Tunnel endpoint publication can precede public DNS propagation. The client therefore retries only initial DNS/TCP connection setup with bounded backoff (up to ten attempts); certificate/protocol errors still fail immediately. Connection setup duration, retry count and backoff wait are reported separately from steady-state request measurements. If the retry budget is exhausted, the test fails rather than counting startup waiting as transfer latency.


## Batch-size scaling sweep

The next test extends the initial 32-tile comparison to 1, 8, 32 and 128 8x8 tiles, with three repetitions per size. It uses one persistent TLS connection and alternates whether individual requests or the combined request run first. This is designed to locate the request-amortisation crossover and observe whether application-frame overhead continues to fall as the tile group grows. The sweep remains intentionally small; it does not fan out additional runners.


## Adaptive lattice coalescer

The first coalescer implementation groups compatible tiles while enforcing three independent boundaries:

1. Maximum tiles per batch (default 32, configurable).
2. Maximum encoded request-frame bytes (default 64 KiB, never above the MFLB 1 MiB protocol ceiling).
3. Maximum queue residence time (default 5 ms); partial batches flush at their latency deadline.

Tile order is preserved. Duplicate tile IDs are separated into different batches because MFLB v1 requires IDs to be unique within a frame. An individual tile that cannot fit its configured frame budget is rejected rather than silently fragmented.

The current policy is bounded and time/size adaptive, but its default thresholds are conservative configuration values, not learned values. Once the 1/8/32/128 tile sweep has repeatable results, the scheduler can tune the tile/byte target from observed RTT, throughput, queue depth and the caller's latency budget. That feedback controller should be introduced separately from this deterministic packing layer.


## Verified batch-size sweep — 2026-12-28

[GitHub Actions run #52223792326](https://github.com/pirateal/MatrixFlow/actions/runs/52223792326) completed successfully with both Ubuntu x86-64 server and Ubuntu ARM64 client jobs. The server-side unit suite passed **37 tests**, including MFLB framing, coalescer limits, queue deadlines, duplicate-ID handling, and bounded DNS retry behavior.

All measurements use the same established TLS connection. Each tile is an 8x8 FP4 tile, so the workload performs 64 additions per tile. Three repetitions were collected for each size; reported throughput is the median end-to-end logical addition rate for each path.

| Tiles | FP4 additions | Individual requests (median) | One coalesced request (median) | Speedup | Application frame bytes reduced |
|---:|---:|---:|---:|---:|---:|
| 1 | 64 | 56.8 ms | 58.8 ms | 0.92x | 0.00% |
| 8 | 512 | 388.1 ms | 50.5 ms | 7.69x | 47.73% |
| 32 | 2,048 | 1.653 s | 53.4 ms | 30.95x | 52.84% |
| 128 | 8,192 | 6.446 s | 58.0 ms | 112.73x | 54.12% |

All individual and coalesced responses passed exact FP4 result comparison and SHA-256 frame verification. The 128-tile request and result remained well below the 64 KiB coalescer frame budget.

### Interpretation and current policy

- One tile should be sent directly; coalescing a single tile adds a small amount of local framing/policy overhead and did not improve latency.
- Eight tiles already amortise the sequential HTTPS round trips substantially on this tunnel route.
- Larger groups gain more throughput. The 128-tile test reached a median end-to-end rate of about 141,247 logical FP4 additions/s compared with about 1,271 additions/s when the same work was sent as 128 serial requests.
- This ratio is specific to sequential request/response dispatch through a temporary Cloudflare tunnel. It does not compare against pipelined or multiplexed requests, direct sockets, or a faster LAN, and does not establish an arithmetic-kernel speedup.
- The coalescer's default maximum is therefore set to 128 tiles, with a 64 KiB encoded-request budget and 5 ms oldest-item deadline. Whichever limit is hit first flushes the batch. This is a measured experimental cap, not a universal optimum; the scheduler should retain per-workload latency budgets and later learn from actual transport metrics.

The current implementation is bounded by tile count, encoded bytes and queue residence time. The next adaptive-controller step should change these limits only from measured RTT, throughput, backlog and caller latency requirements. It must not wait indefinitely just to create a larger packet.
