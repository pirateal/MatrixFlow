# HyperCloud Distributed AI Inference — Build Plan

**Branch:** `matrixflow-hypercloud-distributed-ai-v1`  
**Base:** `matrixflow-hypercloud-foundation-v1`  
**Status:** Research and implementation track; no production inference service is claimed.

## Objective

Add a model-serving layer to MatrixFlow HyperCloud that can place transformer/LLM inference across authenticated CPU-first Ubuntu x86-64 and ARM64 workers, reuse the existing HardwarePool, routed fabric, distributed storage and agent protocol, and expose a stable OpenAI-compatible API.

This is an extension of HyperCloud, not a second worker pool, network, storage system or agent framework. Keep `main` untouched and do not merge without explicit approval.

## Current starting point

Existing repository components to extend:

- `experiments/hypercloud/control_plane.py`: thin facade over the existing HardwarePool; owns the service catalog and task submission/status.
- `experiments/hardware_pool/`: worker registry, leases, capability-aware scheduling, standby promotion and task execution.
- `experiments/network_node/tun_mux_overlay.py` and routed-device/MuxTunnel components: authenticated worker connectivity and service routing.
- `experiments/distributed_storage/`: content-addressed chunks, integrity verification and replica operations.
- `experiments/agent_network/llm_client.py`: stdlib OpenAI-compatible client for a local llama.cpp endpoint; returned tool calls are parsed separately and are not executed by the client.
- `experiments/distributed_llm/`: four-runner llama.cpp RPC proof-of-concept workflow and benchmark runner.

Previously tested results must remain distinguishable from current branch qualification:

- Four-runner llama.cpp RPC with Gemma 3 1B Q4_K_M: approximately 6.82 generated tokens/s distributed versus 35.0 tokens/s single-host in a prior test; distributed prompt processing approximately 5.45 tokens/s. This demonstrated execution, not a speedup.
- Petals-style distributed generation previously passed with SmolLM-135M (~1.30 tokens/s) and BLOOM-1.1B (~0.73 tokens/s).
- Qwen3-30B-A3B Q4_K_M and LFM2-24B-A2B were candidate experiments, not qualified HyperCloud serving models.
- The existing four-runner Qwen2.5-32B llama.cpp RPC workflow is a proof-of-concept. Its workflow and artifacts must be inspected before reusing it; do not infer a successful run from the presence of the workflow.

## Design decision: support three execution modes

### Mode A — replicated model / request parallelism (first production-shaped milestone)

Each eligible worker hosts a complete copy of a model. HyperCloud routes independent requests to replicas using measured load, memory headroom, model cache presence and health. This is the most practical first distributed service over a network because tokens do not require a cross-node collective at every transformer layer.

Use this mode for:
- concurrent user requests and agent tasks;
- mixed x86-64 and ARM64 pools where a compatible quantized runtime exists;
- resilient inference with worker loss and retry;
- throughput scaling rather than making one request faster.

A model replica is not counted ready until the runtime health check passes, the exact model revision and digest are verified, and a real generation smoke test succeeds.

### Mode B — pipeline / layer partitioning (second)

Partition transformer blocks into ordered stages on different workers. Hidden-state activations move between stages; the scheduler must account for stage balance, activation size, network RTT, model residency and per-stage memory. This can make a model fit across multiple hosts, but sequential stage transfers add latency and each stage must preserve tokenizer, model config, dtype/quantization and KV-cache semantics.

Prototype using a Petals-like stage protocol or a supported runtime. Do not claim generic Hugging Face pipeline parallelism until the exact model architecture and runtime are validated.

### Mode C — tensor/weight RPC sharding (experimental only)

Retain llama.cpp RPC as a controlled experiment. It can place weights and KV cache on remote devices, but RPC is documented as experimental and insecure. Run only on disposable workers behind the authenticated MatrixFlow overlay, with private bind addresses, bounded quotas and no public RPC exposure.

Do not assume tensor parallelism across geographically or logically separate CPU runners will be fast. Hugging Face Transformers tensor parallelism relies on frequent collectives and is best suited to fast intra-node accelerator links. Measure end-to-end decode throughput and network traffic; keep it as a capacity experiment, not the default serving path.

## Model/runtime strategy

Start with GGUF + llama.cpp for the CPU-first path because it is already integrated and previously tested. Add Transformers as a separate runtime adapter for model families that benefit from native PyTorch support; do not make PyTorch a mandatory dependency for every worker.

Candidate qualification order:

1. Gemma 3 1B Q4_K_M — small known-good correctness and runtime baseline.
2. Qwen3.5 4B or another previously tested small instruct model — tool-call and chat-format qualification, after confirming exact GGUF/runtime compatibility.
3. LFM2-24B-A2B or Qwen3-30B-A3B MoE — capacity/placement experiments only after checking actual artifact size, RAM, supported architecture and quantization.
4. Larger dense or MoE models only after memory admission and model-cache behavior are reliable.

No model name implies tool-call support. Validate each model's chat template, tool schema behavior, structured output, context length and actual runtime build.

## Control-plane contracts to implement

Extend the existing Hypercloud catalog and worker capabilities with versioned AI service records; do not add a second registry.

### Model manifest

Required fields:
- `model_id`, exact upstream repository and immutable revision;
- model format and quantization;
- artifact SHA-256, byte size and verified chunk manifest;
- runtime name/version/build features;
- tokenizer and chat-template identity;
- context limit and declared memory requirement;
- supported architectures and license metadata.

Secrets and access tokens must never be part of the manifest or logs.

### Inference request

Required fields:
- request ID and idempotency key;
- model ID and task mode (chat, completion, embeddings only when supported);
- bounded messages/input and generation limits;
- optional tool schemas, never executable code;
- deadline, priority and caller policy context.

### Replica state

Track:
- worker ID and lease generation;
- model digest and runtime identity;
- loading/ready/draining/unhealthy state;
- free memory, active requests, queue depth and measured tokens/s;
- heartbeat and last successful smoke test.

### Result and telemetry

Return OpenAI-compatible response fields plus internal request ID, model digest, worker IDs, timing breakdown, token counts and retry metadata. Do not expose credentials, raw private addresses or lease tokens.

## Safety and reliability requirements

- No arbitrary shell, Python or code execution from model output.
- Tool calls are proposals. The existing MatrixFlow policy and tool registry must authorize each call independently.
- Model acquisition is allowlisted and digest-verified; no untrusted model code or remote custom model code is executed.
- All model traffic stays on authenticated named service routes; no public llama.cpp RPC ports.
- Enforce per-request token, context, payload, concurrency, memory and wall-time limits.
- Lease fencing prevents stale workers from completing requests after reassignment.
- Retry only when safe; generation may not be deterministic and must carry attempt metadata.
- Redact prompts and completions from routine telemetry by default. Store them only with explicit test policy and bounded retention.
- Distinguish unavailable, loading, unhealthy and ready; never fabricate capacity or model availability.

## Benchmark matrix and acceptance gates

Run on actual observed workers, not mocked capacity. Record architecture, CPU flags, cache topology, RAM, free memory, runtime version, model digest, network RTT/bandwidth and storage/cache hit state.

| Test | Topology | Purpose |
|---|---|---|
| Baseline | one worker, one model | correctness and single-host prompt/decode baseline |
| Replicas | 2 and 4 full copies | aggregate request throughput and routing correctness |
| Pipeline | 2 and 4 stages | model-fit feasibility, stage latency and generated tokens/s |
| RPC shard | 2 and 4 workers | remote placement, network cost and model-fit comparison |
| Failure | remove one replica/stage | health withdrawal, lease fencing, safe retry/recovery |
| Cache | cold and warm model | download, verification, load time and cache reuse |
| Agent | tool-call round trip | schema correctness, policy enforcement and no unauthorized execution |

Report prompt tokens/s, decode tokens/s, end-to-end latency (median/P95), concurrent request throughput, peak RSS, memory headroom, bytes transferred, model load time, cache hit ratio, retries and exact correctness checks. Compare against a single-worker baseline; do not call aggregate memory a shared address space.

Acceptance gates:
1. A single-worker inference endpoint passes deterministic smoke tests and emits truthful telemetry.
2. Two full replicas serve concurrent requests with correct routing and no cross-request leakage.
3. Worker loss withdraws the route and prevents stale lease completion.
4. Model artifacts are reused only after digest verification.
5. Tool-call responses cannot bypass MatrixFlow authorization.
6. Pipeline/RPC modes are separately labelled experimental until measured and qualified.

## Immediate implementation sequence

1. Inspect and document the current four-runner RPC workflow and artifacts; avoid duplicating it.
2. Add model manifest validation and a model/runtime capability schema.
3. Add a Hypercloud AI service adapter that registers model replicas against existing workers and leases.
4. Implement single-worker llama.cpp OpenAI-compatible smoke test and telemetry.
5. Implement replicated request routing across two workers.
6. Add failure and model-cache tests.
7. Only then prototype pipeline partitioning and compare it with RPC sharding.
8. Add a Transformers adapter for model families where its supported distributed plan is appropriate.

## References

- llama.cpp RPC documentation: https://github.com/ggml-org/llama.cpp/tree/master/tools/rpc
- Hugging Face Transformers tensor parallelism for inference: https://huggingface.co/docs/transformers/en/perf_infer_gpu_multi
- MatrixFlow Hypercloud architecture: `docs/hypercloud/HYPERCLOUD_PLATFORM_ARCHITECTURE.md`
