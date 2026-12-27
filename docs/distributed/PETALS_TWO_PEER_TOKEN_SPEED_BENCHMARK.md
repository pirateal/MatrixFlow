# MatrixFlow Two-Peer Petals Distributed Inference and Token-Speed Benchmark

**Status:** Distributed inference validated; measured throughput benchmark instrumentation committed, awaiting a fresh workflow run.  
**Repository:** `pirateal/MatrixFlow`  
**Branch:** `cache-aware-matrixflow-lab`  
**Model:** `bigscience/bloom-560m`  
**Execution:** CPU-only Petals workers using Hivemind DHT discovery and MatrixFlow-configured static libp2p relay peers.

## 1. Milestone: two independent workers executed one model

The successful GitHub Actions run **52073339769** (commit `9558d5cc7db7cc819c51fec1c83311b007763c91`) completed all three jobs: peer 0, peer 1, and the inference client.

The 24 transformer blocks were split across two workers:

| Worker | Assigned blocks | Result |
|---|---:|---|
| peer-0 | 0–11 | Loaded and served |
| peer-1 | 12–23 | Loaded and served |
| Client route coverage | 24/24 | PASS |

The client discovered two workers, established the distributed route, completed a tensor forward through the remote transformer stack, and then performed eight autoregressive decode calls. The run reported:

- DHT bootstrap: PASS
- Worker relay transport diagnostics: PASS
- Remote block coverage: 24/24
- Remote worker count: 2
- Synthetic hidden-state tensor RPC: PASS, shape `(1, 1, 1024)`
- Synthetic RPC elapsed time: approximately **0.698668 seconds**
- Distributed Petals forward: PASS
- Eight KV-cache decode steps: PASS
- Token generation: PASS

The generated text was a short fragment: “The first step is to determine the number of”.

This is evidence of real distributed model execution: separate workers served different transformer block ranges and the client invoked the model through those remote blocks. It is not merely a connectivity ping.

## 2. What the first run did not measure

The 0.698668-second value is the isolated synthetic hidden-state forward test. It is **not** a token-generation latency and must not be used to calculate tokens/second.

The first successful run established functional correctness, but it did not provide a sufficiently instrumented throughput baseline. In particular, it did not establish sustained tokens/second, network bytes per token, direct-connect performance, or RDMA capability.

## 3. Token-speed benchmark instrumentation

The client now times each individual `model.generate(..., max_new_tokens=1)` call inside the persistent Petals inference session. It emits:

- `GENERATION_SECONDS`: elapsed time for the complete measured decode session.
- `TIME_TO_FIRST_TOKEN_SECONDS`: elapsed time from the generation timer start to completion of the first token call. This includes first-step/prompt processing and is not a pure network latency.
- `TOKENS_PER_SECOND`: generated token count divided by complete session elapsed time, including the first token.
- `DECODE_TOKENS_PER_SECOND`: tokens after the first divided by the sum of their individual decode-call times. This excludes first-token/prefill cost and is a useful steady-state approximation.
- `PER_TOKEN_LATENCIES_SECONDS`: individual per-call timings.
- Median, minimum, and maximum per-token call latency.

The JSON artifact `petals_distributed_metrics.json` contains these values along with model, transport, worker count, block count, prompt, and generated output.

The workflow has been configured to request **32 new tokens** (subject to an earlier EOS token). This gives a more useful measurement window than the original eight-token smoke test while remaining within the workers' configured KV-session length limit.

## 4. How to interpret the measurements

The benchmark reports two different throughput figures deliberately:

1. **Including-first-token throughput** is the practical end-to-end rate for this short request. It includes the first call's prompt/prefill cost.
2. **Decode-only throughput** estimates the rate after the KV cache is populated. It is generally the more useful figure for comparing autoregressive token generation, but it is based on a small number of sequential calls and is not a long-duration production benchmark.

Each decode call is sequential because the next token depends on the previous token. Per-call timings include model execution and communication involved in that call; they are not pure network timings.

For credible comparisons, retain the same model, block split, prompt, token count, runner class, relay configuration, and concurrency. Repeat runs and report median plus spread. GitHub-hosted runners are shared/ephemeral environments; CPU and network contention can vary between runs.

## 5. Transport and hardware caveats

The successful path used libp2p relay connectivity and DHT discovery. It did **not** demonstrate direct worker-to-worker networking or RDMA/RoCE. Relay circuit counts prove that relay transport paths were available, not that the workers are physically adjacent or share a rack, motherboard, or dedicated network fabric.

The current workflow is CPU-only. No GPU acceleration or dedicated physical host allocation is assumed.

## 6. Next measurement sequence

1. Run the updated workflow and preserve the JSON metrics artifact and full client/worker logs.
2. Record total generation time, first-token time, decode-only tokens/sec, and per-token latency distribution.
3. Repeat the same run several times to establish a baseline range.
4. Add network byte counters and worker/client CPU and memory telemetry where the runner environment exposes reliable counters.
5. Only then compare worker counts or transport paths. Keep relay mode as the known-working reference.
6. Investigate direct connectivity and RDMA separately; report them as unavailable unless end-to-end transfers are actually verified.
7. After a conventional baseline exists, prototype MatrixFlow tensor payload encoding. Verify exact tensor reconstruction first, then measure bytes saved and encode/decode overhead against the baseline.

## 7. Reproduction

Open the GitHub Actions workflow **MatrixFlow Petals Two-Peer BLOOM-560M Inference** on branch `cache-aware-matrixflow-lab` and run it manually. The workflow is also configured for pushes that change its workflow file on that branch.

On completion, download the `petals-two-peer-inference` artifact. Inspect `petals_distributed_metrics.json` and `petals-two-peer-client.log`. Confirm all three jobs succeeded and that the client reports `REMOTE_BLOCK_COVERAGE=24/24`, `DISTRIBUTED_PETALS_FORWARD=PASS`, and `TOKEN_GENERATION=PASS` before accepting the speed result.

**Acceptance rule:** a speed figure is valid only when it comes from a completed run that also passes the distributed inference checks. Keep functional validation and performance measurement as separate reported results.
