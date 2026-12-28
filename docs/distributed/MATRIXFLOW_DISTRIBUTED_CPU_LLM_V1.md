# MatrixFlow Distributed CPU LLM Inference v1

**Branch:** `matrixflow-distributed-cpu-llm-v1`  
**Purpose:** build a reproducible CPU-only multi-server inference system, starting with a four-runner correctness pilot and progressing toward resource-aware pipeline and MoE execution.

## Executive decision

Do not assume that splitting one autoregressive model across more CPUs increases single-request token speed. MatrixFlow's existing controlled Petals 1/2/4-peer run shows the opposite for this short sequential workload:

| Peers | BLOOM-560M generation rate |
|---:|---:|
| 1 | 2.006 tokens/s |
| 2 | 1.917 tokens/s |
| 4 | 1.198 tokens/s |

All three scenarios used the same 12-token benchmark workflow, but the measurements are still short CI-runner samples, not production-grade sustained benchmarks. They establish that additional network hops can cost more than the extra CPU capacity saves.

A separate four-runner llama.cpp RPC experiment successfully executed a 1B model across four CPU RPC devices. Its recorded decode rate was 5.58 tokens/s versus 22.1 tokens/s for the local CPU baseline. That was a correctness/capacity demonstration, not acceleration.

**Therefore MatrixFlow will implement and measure two distinct modes:**

1. **Capacity mode:** split model weights/layers across workers so a model can fit in aggregate RAM when it does not fit on one host.
2. **Throughput mode:** use multiple concurrent requests, pipelined stages, or MoE expert parallelism to keep CPUs busy and increase aggregate tokens/s.

Do not merge these two performance claims.

## Current pilot

The new workflow is `.github/workflows/matrixflow-llamacpp-rpc.yml` on this branch. It revives the previously paused four-runner RPC harness but switches the test back to a small, bounded model:

- Four independent GitHub-hosted CPU runners.
- llama.cpp built with `GGML_RPC=ON`.
- One CPU RPC device on each runner.
- Four worker threads per RPC server.
- Gemma 3 1B Instruct, Q4_K_M, pinned revision `f9c28bc`.
- 512-token context and 32 requested output tokens.
- Run-scoped authenticated Chisel reverse tunnels; RPC listeners remain loopback-only.
- Per-runner CPU/RAM/disk inventory, memory sampling, RPC graph-compute proof and artifacts.

The workflow is intended as a short functional smoke test. GitHub-hosted runners are ephemeral shared environments and are not evidence of dedicated physical server capacity.

## Execution architecture

### Control plane

- Coordinator owns the request/session and model manifest.
- Resource registry records node identity, architecture, CPU features, physical/logical core visibility, usable RAM/cgroup limits, memory bandwidth when measurable, network RTT/bandwidth and current load.
- Heartbeats expire stale workers; scheduler must never assign work based only on advertised capacity.
- Every task carries a request ID, model revision/hash, tensor/block range, deadline and integrity metadata.

### Data plane

- Persistent authenticated bidirectional connections.
- TCP/QUIC relay fallback for arbitrary networks.
- Direct TCP where reachable.
- RDMA/RoCE only after hardware and end-to-end transfer qualification.
- Keep unauthenticated llama.cpp RPC behind a private overlay or authenticated tunnel; never expose its RPC port to the public internet.

### Inference modes

**A. Layer/model sharding**

Partition transformer layers or tensor ranges across CPU workers. This pools memory, but sequential layer dependencies and network round trips can reduce decode speed. Use this mode when model capacity is the primary requirement.

**B. Pipeline execution**

Assign contiguous layer stages to workers. Batch or overlap independent requests across stages so a worker can process request N while another stage processes request N-1. Measure pipeline fill/drain cost and per-stage imbalance.

**C. MoE expert execution**

Keep router/attention and shared layers in designated stages; place expert groups on workers selected by measured CPU and memory capability. Dispatch only the selected token activations to the relevant expert workers, then combine returned expert outputs. Begin with a small synthetic MoE correctness test before loading a large model.

**D. Request parallelism**

For multiple independent users, schedule requests across replicas or pipeline lanes. Report aggregate throughput separately from per-request latency. Do not claim faster single-stream generation from a result that only improves concurrent throughput.

## MatrixFlow integration plan

MatrixFlow's FP4/multidimensional representation is an experimental backend, not a prerequisite for the conventional baseline.

1. Establish exact reference execution with llama.cpp/Petals.
2. Record tensor shapes, dtype, layout, model hashes and network bytes.
3. Prototype MatrixFlow tile envelopes for activations and expert payloads.
4. Verify byte-exact round trips where lossless transport is claimed.
5. For lossy or quantized representations, measure max/mean error, logit deviation and generated-token agreement.
6. Benchmark encode/decode overhead and end-to-end tokens/s against plain tensor transport.
7. Keep the baseline backend available for fallback and correctness comparison.

## Benchmark protocol

Every run must report:

- Worker count and measured CPU/RAM/cgroup limits.
- Model repository, immutable revision, file size and SHA-256.
- Prompt tokens, generated tokens and context length.
- Time-to-first-token.
- Decode-only tokens/s and per-token p50/p95 latency.
- Aggregate tokens/s under 1, 2, 4 and 8 concurrent requests.
- CPU utilisation/time per worker and peak RSS.
- Bytes sent/received per worker and per generated token.
- Queueing, scheduling and pipeline idle time.
- Worker graph-compute / block-coverage proof.
- Output token IDs or a deterministic output check.

Use greedy decoding and fixed prompts for comparison. Run small tests first; expand only when correctness and early performance justify it. Compare 1-, 2- and 4-worker configurations under the same model, prompt, context, concurrency and runner class.

## Acceptance gates

1. **Four-node smoke test:** all four CPU RPC devices register; each worker proves graph computation; model generates the requested tokens; logs and hardware telemetry are retained.
2. **Capacity validation:** load a model whose weight file exceeds one worker's usable RAM, and prove the actual placement and peak memory on every node.
3. **Controlled baseline:** run local 1-node and distributed 2-/4-node comparisons using identical settings.
4. **Throughput validation:** demonstrate improved aggregate tokens/s with multiple concurrent requests without hiding per-request latency regressions.
5. **MoE validation:** dispatch selected experts to remote CPU workers and compare output/logits with a local reference.
6. **MatrixFlow backend:** only claim acceleration after numerical correctness and end-to-end improvement are independently measured.

## Existing evidence and references

- MatrixFlow Petals 1/2/4-peer scaling workflow: `.github/workflows/matrixflow-petals-scaling.yml`, branch `matrixflow-petals-scaling-benchmark`, successful run [#52087631670](https://github.com/pirateal/MatrixFlow/actions/runs/52087631670).
- Four-peer Petals baseline: `experiments/petals-eight-worker/FOUR_PEER_BASELINE_RESULTS.md`, branch `matrixflow-four-peer-petals-mainline`.
- Four-runner llama.cpp RPC experiment and its previous capacity/latency report: `docs/LLAMACPP_DISTRIBUTED_CPU_V1.md`, branch `matrixflow-llama70b-rpc-v1`.
- llama.cpp RPC documentation describes the RPC backend as proof-of-concept and warns that it is fragile and insecure without a protected network: https://github.com/ggml-org/llama.cpp/blob/master/tools/rpc/README.md
- Arm's distributed CPU inference guide demonstrates layer distribution of a 70B Q4 model across three Graviton CPU instances: https://learn.arm.com/learning-paths/servers-and-cloud-computing/distributed-inference-with-llama-cpp/how-to-2/

## Current status

The four-runner Gemma 3 1B CPU-only pilot has been committed on `matrixflow-distributed-cpu-llm-v1`. Track its result at [Actions run #52291460486](https://github.com/pirateal/MatrixFlow/actions/runs/52291460486). Update this document with measured run data only after the workflow completes.
