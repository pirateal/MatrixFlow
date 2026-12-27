# MFNF milestone 2: two-worker tile execution

This experiment adds a three-job GitHub Actions pipeline:

1. Worker A creates a typed MFNF envelope containing two packed 2x2 signed-INT4 matrices and wraps it in the existing MF4 PEER_DATA frame.
2. Worker B downloads that packet artifact, validates the MF4 frame and MFNF envelope, decodes signed INT4 values, performs the 2x2 matrix product, and uploads the result artifact.
3. An independent validator computes the expected matrix product from its own reference constants and compares the returned values.

Expected result:

```text
[1 2]   [5 6]   [19 20]
[3 4] x [7 7] = [43 46]
```

The 8 INT4 values occupy 4 payload bytes. The result is checked elementwise against an independent scalar reference.

## Transport boundary

The two worker jobs are separate GitHub-hosted runner VMs, but the packet is moved through GitHub Actions artifacts. This proves cross-job serialization, artifact handoff, protocol decoding, arithmetic execution, and independent result validation. It does **not** prove live worker-to-worker TCP, NAT traversal, WAN throughput, or an NVLink-equivalent physical interconnect. Artifact timing must not be represented as network latency.

No public endpoint, reverse tunnel, long-lived credential, paid service, or external relay is used. Desktop-session workflows remain untouched.

## Next milestone

After this baseline passes, build a live authenticated relay client/server in an isolated test harness, initially on loopback and then on an explicitly approved private test endpoint. Preserve the artifact route as a reproducible fallback.


## Milestone 3: authenticated live TCP loopback relay

A separate test harness now opens a real TCP listener bound only to 127.0.0.1. Two independent worker threads establish separate outbound TCP sessions, authenticate with HMAC-SHA256 registration proofs, and exchange an MF4-framed INT4 tile through the relay. The relay verifies a per-packet HMAC before forwarding. Worker B computes the tile and returns the result through the relay to Worker A.

This validates the live socket path, two registered sessions, relay routing, message authentication, MF4/MFNF decoding, and returned computation on one runner. It remains a localhost test: it does not validate TLS, cross-VM networking, NAT traversal, public reachability, or WAN throughput. The shared test token is deliberately ephemeral test material, not a production credential. Production transport must use TLS with proper peer authentication and a managed key lifecycle; do not deploy this test harness publicly.


## Milestone 4: verified TLS transport test (in validation)

The loopback relay has been extended to wrap both worker connections in TLS 1.2 or newer. The client validates the relay certificate and hostname against a one-day, self-signed certificate generated inside the GitHub Actions job. The application-level HMAC registration and tile authentication remain as a second layer; TLS protects the stream in transit.

The certificate and private key are ephemeral CI test material and are not committed. The relay still binds exclusively to 127.0.0.1. This is a TLS integration test, not production identity management, mutual TLS, NAT traversal, or a cross-VM network test. The next network milestone is a persistent outbound worker session with heartbeat, reconnect/backoff, task lease, acknowledgement, and bounded queues, followed by a separately approved private cross-VM test.
