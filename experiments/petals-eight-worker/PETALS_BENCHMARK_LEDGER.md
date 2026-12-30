# MatrixFlow Petals benchmark ledger

## 2026-12-30 — BLOOM-560M 1/2/4 peer scaling

Source: [GitHub Actions run 52087631670](https://github.com/pirateal/MatrixFlow/actions/runs/52087631670).

All three scenarios generated 12 tokens and covered all 24 remote transformer blocks.

| Remote peers | Generated tokens | Generation seconds | End-to-end tokens/s |
|---:|---:|---:|---:|
| 1 | 12 | 5.983253 | 2.006 |
| 2 | 12 | 6.260321 | 1.917 |
| 4 | 12 | 10.014489 | 1.198 |

Interpretation: more sequential Petals peers did not improve decode speed in this small-model test. Network and per-hop overhead dominated. Keep one/two/four peer comparison as a regression baseline.

## 2026-12-30 — Hermes 3 Llama 3.1 8B, four Xeon workers

Source: [GitHub Actions run 52731485471](https://github.com/pirateal/MatrixFlow/actions/runs/52731485471).

- Model preflight and four-way 32-layer partition passed.
- Four worker routes and 32/32 remote blocks were discovered.
- Four inference RPC streams opened.
- The first 524,834-byte ExpertRequest was sent by the client, but a worker received only 98,295 bytes before the stream reset.
- Raw echo diagnostic passed 64 KiB but failed at 256 KiB, 1 MiB and 4 MiB. Worker logs showed 114,688 bytes received before reset on larger probes.

Interpretation: the failure is after model discovery and stream opening, in large payload delivery through the public Petals/libp2p relay path. The exact cause (relay limit, stream backpressure, or implementation issue) remains unproven.

## 2026-12-30 — Relay-safe Hermes 8B retry

Commit: `3375c074116d038b8788ef961877ffee27b8c1f4`.

Workflow changes:
- Set `MF_PREFILL_CHUNK_TOKENS=4`. With 4096-wide FP32 hidden states, an activation chunk is approximately 64 KiB before protocol overhead, below the observed ~112 KiB failure point.
- Set `MF_SKIP_RAW_ECHO_PROBES=1` to avoid spending relay capacity on optional large echo probes before inference.
- Preserve 32 generated tokens and collect decode tokens/s separately from end-to-end tokens/s.
- Require the workflow log to confirm four-token prefill chunks.

Retry: [GitHub Actions run 52736243752](https://github.com/pirateal/MatrixFlow/actions/runs/52736243752).

At the time this ledger entry was written, Petals runtime/model preflight was still installing. No successful generation or token speed is claimed for this retry.

## Next qualification gates

1. Confirm 4-token prefill completes across all 32 remote blocks.
2. Confirm at least one KV decode RPC and then all 32 requested generated tokens.
3. Record decode tokens/s, end-to-end tokens/s, peer/relay paths, and resets.
4. If 4-token chunks still reset, test a direct MatrixFlow relay data path; do not treat public Petals relays as the production data plane.
