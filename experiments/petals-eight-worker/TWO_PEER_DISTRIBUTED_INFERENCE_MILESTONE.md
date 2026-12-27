# MatrixFlow Petals Two-Worker Milestone

**Status:** Distributed inference verified; throughput benchmark instrumentation added  
**Repository branch:** `cache-aware-matrixflow-lab`  
**Verified run:** [GitHub Actions run 52073339769](https://github.com/pirateal/MatrixFlow/actions/runs/52073339769)  
**Verified commit:** `9558d5cc7db7cc819c51fec1c83311b007763c91`

## 1. Objective

Demonstrate that two independent GitHub Actions CPU workers can host separate portions of one transformer model and execute a client-requested forward pass and autoregressive token generation across both workers.

## 2. Configuration failure and correction

The initial run failed before inference. One of the seven configured static relay multiaddresses contained an invalid libp2p peer ID:

```text
StringParseError: Invalid MultiAddr
Invalid CID: 12D3KooWGZjwcCwixACHtQJGs6bWbNJvy2TMKRu1p1xGk3yCgY9
```

This was a malformed relay configuration, not evidence that the runners were unable to communicate. The invalid relay address was removed in commit `9558d5cc7db7cc819c51fec1c83311b007763c91`.

## 3. Verified successful execution

Run `52073339769` completed successfully across all three GitHub Actions jobs:

| Component | Verified result |
|---|---|
| Independent CPU workers | 2 |
| Model | BLOOM-560M |
| Peer 0 assignment | Transformer blocks 0–11 |
| Peer 1 assignment | Transformer blocks 12–23 |
| Remote block coverage | 24/24 |
| Client relay circuits | 3 |
| Peer 0 relay circuits | 6 |
| Peer 1 relay circuits | 7 |
| DHT bootstrap | PASS |
| Tensor RPC | PASS |
| Distributed Petals forward | PASS |
| Autoregressive decode RPCs | 8 successful steps |
| Token generation | PASS; 8 new tokens |

The client performed a real remote tensor operation:

```text
DIRECT_RPC_TEST=START shape=(1,1,1024) hidden_size=1024
DIRECT_RPC_TEST=PASS output_shape=(1,1,1024)
DIRECT_RPC_SECONDS=0.698668
DISTRIBUTED_PETALS_FORWARD=PASS
```

The client then completed eight successive KV-cache decode calls and generated:

```text
The first step is to determine the number of
```

This establishes distributed model execution, rather than merely proving that the workers can exchange control messages.

## 4. What this result does and does not prove

**Proven:**
- Two separate runner processes hosted different ranges of the same BLOOM-560M transformer.
- The client discovered both workers and saw complete block coverage.
- Relay transport circuits were established.
- A tensor traversed the distributed model path and returned a valid finite tensor of the expected shape.
- The distributed model generated eight tokens through repeated inference-session decode requests.

**Not yet proven:**
- Direct worker-to-worker connectivity without relays.
- RDMA, RoCE, or any hardware-level interconnect.
- Dedicated physical machines or physical proximity of the GitHub runners.
- Sustained throughput, scalability, or performance superiority over a single worker.
- A reliable network-bytes-per-token measurement.

The successful run used libp2p/Hivemind relay connectivity. It must not be described as RDMA.

## 5. Baseline performance data

The successful run recorded a synthetic full-sequence remote forward latency of **0.698668 seconds** for an input tensor shaped `(1, 1, 1024)`.

Eight generated tokens were confirmed, but the earlier run did not expose a reliable generation-duration value in the captured result summary. Therefore, a historical tokens/second figure is **not available** and must not be estimated from the RPC latency.

## 6. Token-speed benchmark instrumentation

The Petals client now records, for each decode request:

- Per-step elapsed seconds.
- Time to first generated token (including initial prompt/prefill work).
- Total generation wall time.
- End-to-end generated tokens per second.
- Decode-only tokens per second, excluding the first step when enough tokens are generated.

The client writes these values into `petals_distributed_metrics.json` and prints machine-readable log markers:

```text
KV_DECODE_STEP=... seconds=...
GENERATION_SECONDS=...
TIME_TO_FIRST_TOKEN_SECONDS=...
END_TO_END_TOKENS_PER_SECOND=...
DECODE_ONLY_TOKENS_PER_SECOND=...
DECODE_STEP_SECONDS=[...]
```

Definitions:

```text
end_to_end_tokens_per_second = generated_token_count / total_generation_wall_seconds

decode_only_tokens_per_second =
    (generated_token_count - 1) / sum(decode_step_seconds[1:])
```

The end-to-end figure is the primary user-visible metric. Decode-only throughput is a secondary diagnostic that removes first-token/prefill overhead. Both must be reported with token count, prompt, model, worker count, and transport.

## 7. Next benchmark procedure

1. Manually dispatch **MatrixFlow Petals Two-Peer BLOOM-560M Inference** on `cache-aware-matrixflow-lab`.
2. Confirm all three jobs pass and that the client log contains both throughput markers.
3. Download the `petals-two-peer-inference` artifact and retain the JSON metrics with the run ID and commit SHA.
4. Repeat at least three times under the same configuration; report each run and median rather than relying on one short sample.
5. Record time-to-first-token, end-to-end tokens/s, decode-only tokens/s, per-step latency, RPC latency, worker CPU/RAM, and network byte counters where measurable.
6. Only after establishing a repeatable two-worker baseline, compare different worker counts or transport paths.

## 8. MatrixFlow follow-on

After the conventional Petals baseline is stable, evaluate an optional MatrixFlow tensor transport/representation path. Begin with exact lossless encode/decode and tensor-equality checks. Measure encoded bytes, encode/decode CPU time, transfer time, and end-to-end token rate separately. Do not conflate lossless representation with lossy FP4 quantization, and do not claim a speedup until end-to-end measurements demonstrate one.

---
This document separates verified observations from planned experiments. Update the benchmark table only from retained workflow artifacts and logs.
