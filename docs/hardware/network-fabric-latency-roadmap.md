# MatrixFlow Network Fabric: latency and throughput work

## Current baseline

The first MHRF prototype uses GitHub issue #526 as a control-plane relay. Each worker publishes a synthetic 1 KiB packet and peers verify its byte count and SHA-256 digest. This proves cross-runner discovery and integrity, but it is not a direct socket connection and its timing includes GitHub API and polling delay.

## Worker improvements in this revision

- Reduce peer polling from roughly 60 seconds to roughly 10–12 seconds.
- Publish heartbeat/packet state every 60 seconds rather than every three minutes.
- Record the age of a peer heartbeat when its packet is observed. This is an end-to-end observation-age metric, not pure network RTT.
- Record average GitHub API GET duration in periodic worker telemetry.
- Ignore peers whose lifecycle state is no longer online.
- Publish an explicit finished state on graceful worker shutdown, preventing a completed job from looking live until its heartbeat ages out.

The increased polling rate is a measured trade-off: it improves detection time but increases GitHub API calls. Track API response duration, rate-limit responses, and polling errors before reducing the interval further.

## Measurement definitions

- **API GET duration:** local elapsed time for one issue-comments API request.
- **Peer observation age:** local receive time minus the peer's published timestamp. Includes peer publish interval, API propagation, polling interval, and clock skew.
- **Integrity:** received payload length and SHA-256 match.
- **Useful throughput:** verified application payload bytes divided by elapsed transfer time. Do not report the GitHub issue API's internal bandwidth as peer-to-peer throughput.
- **Availability:** workers with a recent online heartbeat, separate from jobs merely queued or running.

## Staged performance plan

1. Establish repeatable 1 KiB relay baseline on all available architectures.
2. Measure API request latency and peer observation age over at least 10 minutes.
3. Compare 10-second, 5-second, and adaptive polling only if rate-limit headroom permits.
4. Build a separate authenticated data plane for 1 KiB, 64 KiB, 256 KiB, and 1 MiB payloads. Keep GitHub issue comments for discovery and coordination only.
5. Compare HTTPS streaming and WebSocket/QUIC relay paths; measure median, p95 and p99 latency, sustained throughput, retries, loss, and CPU use.
6. Attempt direct peer paths only where outbound rendezvous and NAT conditions permit. Treat tunnel-relayed and direct paths as different results.

## Security and lifecycle

The public issue is not a secret store. Use synthetic data only. A future data plane must authenticate workers without publishing bearer tokens or shared secrets in issue comments. Hosted VMs are decommissioned after their jobs; each cycle is a fresh allocation, so preserve only explicit registry and benchmark artifacts.
