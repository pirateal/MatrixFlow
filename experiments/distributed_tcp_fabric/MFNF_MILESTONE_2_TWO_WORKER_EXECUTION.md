# MFNF milestone 2: two-worker tile execution

This experiment adds a three-job GitHub Actions pipeline:

1. Worker A creates a typed MFNF envelope containing two packed 2x2 signed-INT4 matrices and wraps it in the existing MF4 PEER_DATA frame.
2. Worker B downloads that packet artifact, validates the MF4 frame and MFNF envelope, decodes signed INT4 values, performs the 2x2 matrix product, and uploads the result artifact.
3. An independent validator computes the expected matrix product from its own reference constants and compares the returned values.

Expected result:

```text
[1 2]   [5 6]   [19 22]
[3 4] x [7 8] = [43 50]
```

The 8 INT4 values occupy 4 payload bytes. The result is checked elementwise against an independent scalar reference.

## Transport boundary

The two worker jobs are separate GitHub-hosted runner VMs, but the packet is moved through GitHub Actions artifacts. This proves cross-job serialization, artifact handoff, protocol decoding, arithmetic execution, and independent result validation. It does **not** prove live worker-to-worker TCP, NAT traversal, WAN throughput, or an NVLink-equivalent physical interconnect. Artifact timing must not be represented as network latency.

No public endpoint, reverse tunnel, long-lived credential, paid service, or external relay is used. Desktop-session workflows remain untouched.

## Next milestone

After this baseline passes, build a live authenticated relay client/server in an isolated test harness, initially on loopback and then on an explicitly approved private test endpoint. Preserve the artifact route as a reproducible fallback.
