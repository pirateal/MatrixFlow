# Four-Worker Petals Inference: Speed and Network Investigation

Date: 2026-12-27  
Branch: `cache-aware-matrixflow-lab`  
Evidence run: [GitHub Actions #52090301697](https://github.com/pirateal/MatrixFlow/actions/runs/52090301697)

## Executive finding

The four-worker cluster is genuinely distributing model layers and processing inference requests on all four independent runners. The current speed limitation is not a failure to use the workers. It is a combination of CPU inference cost, the serial dependency between autoregressive decode steps, and the latency/reliability cost of the current relayed transport. Existing logs do not yet separate these costs well enough to assign a percentage to networking versus compute.

The current Petals network path is **Hivemind/libp2p with MatrixFlow's static trusted-relay bootstrap adapter**. It is not yet using the separate MatrixFlow direct TCP/binary data-plane experiment to carry transformer activations. The relay adapter solved peer reachability; it has not demonstrated low-latency, high-bandwidth activation transport.

## Measured model results

| Model | Four-peer blocks | Tokens generated | End-to-end tokens/s | Decode-only tokens/s | Time to first token |
|---|---:|---:|---:|---:|---:|
| SmolLM-135M-Instruct | 30 | 8 | 1.700 | 1.917 | 1.056 s |
| BLOOM-1B1 | 24 | 8 | 0.896 | 1.194 | 3.067 s |
| TinyLlama-1.1B-Chat | 22 | 3, then failed | Not valid | Not valid | Stream disconnected |

End-to-end rate includes prompt processing and first-token delay. Decode-only rate excludes the first generated token. The TinyLlama result is a failed run, not a valid throughput measurement: the API returned HTTP 500 after three streamed tokens with `ConnectionResetError: Connection lost`.

The earlier two-peer SmolLM-135M test was around 1.57–1.64 tokens/s. The four-peer result of 1.70 tokens/s is only a modest increase, not a fourfold speedup. The comparison is useful as a scaling warning, although the runs are not a controlled A/B: thread settings and runtime conditions differed.

## Proof that all four workers processed inference

For both successful four-peer tests, every worker log contained nine received inference requests, nine handler deliveries, and eight successful response sends:

- SmolLM-135M: peers 0, 1, 2 and 3 each received nine requests and sent eight inference responses.
- BLOOM-1B1: peers 0, 1, 2 and 3 each received nine requests and sent eight inference responses.

The extra request is consistent with the initial prompt/prefill step plus the eight generated decode steps. The block partitions were complete and non-overlapping: four disjoint ranges covering all 30 SmolLM blocks or all 24 BLOOM blocks.

TinyLlama also reached all four workers, but only partially completed generation. Peers 1–3 logged four received requests and three responses; peer 0 logged three completed requests/responses before the client connection reset. This is a transport/session failure during a real distributed inference attempt, not a missing-worker simulation.

Each worker process reported four visible CPUs, affinity `[0,1,2,3]`, and four PyTorch intra-op threads. The workflow recorded `nproc=4` and cpuset `0-3`. This verifies four CPUs visible to each worker, but the cgroup CPU quota itself was not emitted by that runner image, so four full core-equivalents per worker are not yet proven.

## What is slowing tokens down

### 1. Each decode token depends on the previous token

Autoregressive generation is a serial dependency: the next token cannot be selected until the current hidden state has passed through the model and the output logits have been computed. Splitting layers across four peers means each decode step must traverse four ordered partitions. The workers all participate, but they are not automatically performing the same token's sequential layers in parallel.

Adding workers increases memory and available aggregate compute capacity. It also adds inter-peer boundaries and coordination. This explains why four workers can make a larger model fit while delivering only a small speed improvement for a small model.

### 2. The current MatrixFlow adapter solves reachability, not the activation data plane

`ipfs_hivemind_patch.py` creates the operational Hivemind P2P transport with the Petals bootstrap peer and a list of static trusted relay peers. Worker logs confirm inbound libp2p relay circuits. The API's `transport` field consequently reports `Hivemind DHT + MatrixFlow static relay`.

That is a working connectivity mechanism, but the transformer hidden-state stream still uses Petals/Hivemind RPC. The MatrixFlow direct TCP/binary packet transport is not wired into these inference RPCs. A separate TCP connectivity or packet-transfer success does not mean Petals is currently using that faster path.

The activations are small: for example, one token of SmolLM's 576-wide FP32 hidden state is 2,304 bytes, and BLOOM-1B1's 1,536-wide FP32 hidden state is 6,144 bytes before protocol framing. This makes bandwidth less likely to be the only bottleneck than per-hop latency, CPU compute and repeated serialization. A high-bandwidth path still matters for larger batches and prefill, but token-by-token decode is particularly latency-sensitive.

### 3. CPU compute and the local output head matter

The workers load the model in FP32. Each peer runs its assigned transformer blocks on CPU. The gateway also runs local model components, including output-logit computation, and it is configured for two PyTorch threads while the worker processes use four. BLOOM-1B1's first-token delay is noticeably higher than SmolLM's; model size, vocabulary projection and CPU execution all need to be separated from network time before changing settings.

### 4. There is a real reliability problem to isolate

TinyLlama's client received a connection reset while the server workers were returning inference responses. The worker logs then recorded an incomplete read as the client closed its stream. This proves a session/transport failure, but does not yet identify whether the root cause is a particular relay, a peer-to-peer stream, or an upstream inference exception. The next instrumented run records per-peer span outcomes so the failing hop can be identified.

### 5. The old timing markers were not network RTT measurements

The old server-side `MFC_SERVER_P2P_RECEIVE elapsed=...` timer measured how long the server awaited the next complete request. It includes the model's inter-token interval and upstream work; it is not a clean network-latency measurement.

Likewise `MFC_SERVER_P2P_SEND=RESPONSE:PASS elapsed=...` measured local protobuf write completion. Values around tens of microseconds do not prove that the remote endpoint received the data in that time. Those markers cannot be used to conclude the relayed network is fast.

## Profiling and validation added

The latest commits add four pieces of measurement:

1. **Worker compute timing:** wraps Petals' actual `TransformerBackend.inference_step` and records each block's CPU execution time, shape and dtype.
2. **Server-to-server transfer counting:** records every incoming Petals `rpc_push` activation message. This distinguishes direct peer forwarding from the client-mediated path.
3. **Client span timing:** records each call for a selected peer and its assigned block range, including input/output bytes, elapsed time and exceptions.
4. **Route and RTT reporting:** records Petals' selected min-latency route and measured gateway-to-peer RTT values. The benchmark now requires all four distinct peers to appear in the route and to process every generated decode step. Each worker workflow also fails if its assigned blocks produce no inference-compute measurements.

The next four-worker matrix run is [#52091292413](https://github.com/pirateal/MatrixFlow/actions/runs/52091292413). It is the profiling/worker-proof run; no new profiler-based latency breakdown is claimed until its artifacts are available.

## First profiler attempt: important correction

The first instrumented rerun completed peer discovery and selected all four workers, but generation never began. The new client-span timing wrapper accidentally read `self.position` from Petals' private `_ServerInferenceSession` object; that class stores the field as `_position`. This instrumentation bug caused an HTTP 500 before the first token request reached a worker. It is not evidence of a network failure or a worker-compute failure.

The wrapper has now been corrected to read `self._position`. The gateway also explicitly pings all four advertised workers before calculating the min-latency route. The next workflow run will repeat the test with the corrected instrumentation.

## Preliminary network-latency evidence

The failed profiler run still produced useful route-discovery ping measurements before generation. Values below are one-off libp2p/Hivemind peer RTT observations from that run, not yet stable averages and not MatrixFlow direct-TCP measurements.

| Model | Measured peer path | RTT |
|---|---|---:|
| SmolLM-135M | worker 0 → worker 1 | 523 ms |
| SmolLM-135M | worker 1 → worker 2 | 151 ms |
| SmolLM-135M | gateway → worker 1 | 388 ms |
| SmolLM-135M | gateway → worker 2 | 377 ms |
| SmolLM-135M | gateway → worker 3 | 1,179 ms |
| BLOOM-1B1 | gateway → worker 0 | 40 ms |
| BLOOM-1B1 | worker 0 → worker 1 | 642 ms |
| BLOOM-1B1 | gateway → worker 1 | 309 ms |
| BLOOM-1B1 | worker 2 → worker 3 | 249 ms |
| BLOOM-1B1 | gateway → worker 3 | 90 ms |
| TinyLlama-1.1B | worker 0 → worker 1 | 1,224 ms |
| TinyLlama-1.1B | gateway → worker 1 | 1,390 ms |
| TinyLlama-1.1B | worker 1 → worker 2 | 982 ms |
| TinyLlama-1.1B | gateway → worker 2 | 688 ms |
| TinyLlama-1.1B | worker 2 → worker 3 | 186 ms |
| TinyLlama-1.1B | gateway → worker 3 | 184 ms |

The measured peer RTTs are high enough to make network latency a serious candidate bottleneck, especially for token-by-token generation. Some gateway-to-worker RTTs were not sampled by Petals' default update because it samples only a subset of peers; the corrected gateway explicitly pings every advertised worker to avoid silently substituting a default estimate. These measurements do not prove that relaying alone caused the slow speed: per-peer span timings and per-block compute timings are required to separate transport from CPU work.

## Improvement plan

1. **Use the measurements to classify each peer hop.** Compare client span time with the sum of server block-compute time. A large residual points to serialization, queueing, relay or RPC overhead; large block time points to CPU execution.
2. **Wire MatrixFlow's direct data plane into Petals.** Keep libp2p relay as discovery/fallback, but establish a separately measured direct TCP/QUIC or MatrixFlow tunnel for activation transfer where the two workers can reach each other. Verify the actual path and measure RTT, throughput, loss and reconnect behavior. Do not assume an external TCP test has changed Petals' transport.
3. **Verify and exploit server-to-server activation forwarding.** The client config advertises `use_server_to_server`; the new `rpc_push` counters will show whether it is actually used. If there are zero pushes, investigate Petals' session metadata path and enable direct activation forwarding only after an A/B test proves correctness and speed.
4. **Tune compute after separating it from transport.** Test client and worker thread counts (1/2/4), CPU affinity/quota, FP32 versus supported reduced-precision or quantized kernels, and output-head cost. Keep numerical/token correctness checks for every variant.
5. **Balance partitions by measured layer time, not just equal layer counts.** Keep all four peers active but shift heavier layers away from slower CPUs and minimize unnecessary cross-peer boundaries.
6. **Benchmark both latency and throughput.** Single-stream tokens/s, prompt prefill throughput, multi-request batching, activation bandwidth and p50/p95 peer latency are distinct metrics. Report them separately.

## Acceptance criteria

A four-peer speed result is valid only when all four distinct worker IDs are in the chosen route, every peer processes the decode steps, each assigned local block executes, output tokens are correct/non-empty, and the run captures per-peer span and block-compute timings. A claimed MatrixFlow networking improvement additionally requires evidence that Petals used the MatrixFlow direct path, plus before/after measurements under the same model, partition, prompt, token count and CPU settings.
