# MHRF Phase 4: direct TCP/IP qualification

## Objective

Establish a measured worker-to-worker TCP baseline independently of the Phase 3 HTTPS relay and Phase 2 RDMA attempts. The metadata broker and temporary HTTPS tunnel are control-plane only. The bulk and latency data path is intended to connect directly to the ARM64 worker's private IPv4 endpoint.

## Test topology

- x86-64 GitHub-hosted worker: TCP client.
- ARM64 GitHub-hosted worker: TCP echo server.
- Authenticated broker: publishes the server's private endpoint and port only.
- Temporary Cloudflare HTTPS tunnel: carries broker metadata only; never carries benchmark payloads.
- TCP endpoint: port 18516, framed persistent TCP stream.

## Measurements

1. 200 sequential request/echo samples with TCP_NODELAY disabled.
2. 200 sequential request/echo samples with TCP_NODELAY enabled.
3. Median, p95, p99, minimum, maximum and mean absolute adjacent-sample RTT delta (jitter indicator).
4. Effective socket send/receive buffer sizes and active TCP congestion-control algorithm.
5. Bulk echo at concurrency 1, 2, 4 and 8, keeping total payload fixed at 16 MiB each direction per level.
6. Exact payload verification with SHA-256 on each 1 MiB frame.

## Interpretation

The latency probe measures application-level TCP round-trip time (RTT), including framing and userspace echo handling. It is not a one-way propagation measurement. The jitter field is the mean absolute difference between adjacent RTT samples, not a standards-based IP packet delay variation measurement.

Bulk goodput counts both directions (32 MiB total) divided by wall-clock time; directional goodput is 16 MiB divided by wall-clock time. The two values must not be conflated.

## Network reachability

A successful metadata exchange does not establish private worker reachability. If the direct TCP connect fails, the report records `TCP_DIRECT_FAILED`; no relay fallback is used. This is a useful result: it identifies network isolation or route/firewall constraints before any TCP tuning is attempted.

The initial test uses the platform's default TCP congestion control and socket buffer settings. TCP_NODELAY is varied for the small-message latency probe; bulk tests use persistent connections and TCP_NODELAY. No buffer or congestion-control tuning is applied until a baseline exists.

## Next steps after first run

- If direct TCP is unreachable, investigate runner network segmentation, routes, security groups and allowed ingress before attempting performance tuning.
- If direct TCP succeeds, repeat the run to establish variance and test chunk sizes, stream counts and TCP buffer settings.
- Capture route and TCP_INFO counters where portable; compare retransmissions and RTT under idle versus loaded conditions.
- Evaluate QUIC or a relay transport separately for hosts where direct private TCP is not permitted.
- Keep HTTPS relay, direct TCP and RDMA measurements in separate transport classes.
