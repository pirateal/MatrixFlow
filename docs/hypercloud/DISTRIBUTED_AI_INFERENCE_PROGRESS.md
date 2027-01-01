# HyperCloud distributed AI inference — implementation progress

**Date:** 2027-01-01  
**Branch:** `matrixflow-hypercloud-distributed-ai-v1`  
**Base:** `matrixflow-hypercloud-foundation-v1`  
**Main:** untouched; no merge performed.

## Implemented on this branch

### Model contract and replica placement

- Validated model manifests bind immutable source revisions, format/quantization, runtime identity, architecture support, memory/context limits and SHA-256.
- Artifact verification streams the file and checks both exact byte size and SHA-256.
- Stateless replica selection consumes live observations rather than maintaining a second worker registry. It rejects unhealthy, stale-digest, incompatible, under-memory and saturated replicas; it chooses the least-loaded eligible worker with measured decode rate as a tie-breaker.

### Private-network OpenAI-compatible gateway

Added `experiments/hypercloud/ai_inference/replica_gateway.py`.

- Selects a ready replica using the manifest and current replica observations.
- Forwards bounded, non-streaming chat-completion requests to the selected llama.cpp-compatible endpoint.
- Requires private, loopback or link-local IP endpoints; rejects public endpoints and credential-bearing URLs.
- Bounds message count, message size, generation tokens, temperature, request bytes, response bytes and request timeout.
- Returns routing metadata separately from the model response.
- Forwards tool schemas as data only. It never executes model-proposed tool calls.
- Owns no worker registry, lease state, model store or network transport. The caller supplies observations and endpoints from the existing Hypercloud control plane and authenticated service routes.

Registered `ai.inference.chat` in the existing Hypercloud service catalog. The service becomes available only when an online worker advertises the matching capability; task submission continues through the existing HardwarePool queue.

## Automated qualification

Latest contract workflow at the time of this record:

- Run [53132121159](https://github.com/pirateal/MatrixFlow/actions/runs/53132121159) — **SUCCESS**, latest code qualification.
- AI model/replica/gateway tests: 22 tests passed.
- Full Hypercloud test discovery: 34 tests passed, including the existing control-plane and telemetry tests.
- Gateway tests use a local HTTP test server and verify routing, response handling, tool-schema forwarding, preservation of assistant tool-call conversation turns without executing them, and rejection of public/credential-bearing endpoints and invalid requests.

Earlier workflow attempts exposed test-authoring mistakes (an incorrect sorted-list index assertion, a literal escaped newline, and an outdated error-message assertion). All were corrected; the final run above is the qualification result.

## Live model experiments — do not overstate results

### Gemma 3 1B Q4_K_M / llama.cpp RPC

- Run [53130602706](https://github.com/pirateal/MatrixFlow/actions/runs/53130602706) was still reported in progress when checked.
- All four workers had completed their llama.cpp builds and were running the MatrixFlow overlay/RPC or controller benchmark steps.
- The earlier single-host baseline is confirmed: prompt 119.8 tokens/s, generation 24.8 tokens/s.
- No distributed generation rate is recorded here until the final artifact proves that inference completed and remote devices were actually used.

### Petals BLOOM-560M four-peer attempt

- Run [53131248242](https://github.com/pirateal/MatrixFlow/actions/runs/53131248242) failed before model serving.
- Peer logs show Hivemind's P2P daemon could not connect to its external bootstrap peers; the client DHT daemon also failed to start.
- The shell-launch defects from earlier runs were corrected, so the latest failure identifies a separate network/bootstrap dependency.
- This is not evidence that BLOOM weights or transformer blocks failed inference. The Petals path currently depends on external DHT/bootstrap connectivity that is not reliably reachable from the hosted runner cohort.

The existing MatrixFlow overlay should be the preferred transport for the next pipeline-parallel implementation. Avoid repeated retries against public bootstrap infrastructure until a private-overlay-compatible Hivemind bootstrap design is demonstrated.

## Hardware evidence already collected

Four Ubuntu 24.04 x86-64 runners reported four logical CPUs each. The inventory is recorded in `AI_INFERENCE_RUNNER_INVENTORY.md`: two Xeon 6975P-C guests with 480 MiB reported L3 each, one Xeon Platinum 8573C guest with 260 MiB L3, and one AMD EPYC 7763 guest with 32 MiB L3. Guest-visible memory was approximately 16.5–16.8 GB per worker.

## Next engineering sequence

1. Capture the final Gemma RPC artifacts and verify actual remote weight placement, generation correctness, tokens/s and network cost.
2. If the RPC path stalls or proves slower, keep it as a capacity experiment and prioritize full-model replicas for request-level parallelism.
3. Connect the new gateway to live HardwarePool/worker telemetry and authenticated service routes; do not create a parallel registry or expose RPC ports publicly.
4. Add model-cache residency and verified artifact retrieval from the existing distributed storage layer.
5. Build a controlled two-stage transformer pipeline over the MatrixFlow overlay, first with a tiny deterministic model/test fixture, then with a supported Hugging Face model.
6. Compare single-worker, two-replica, four-replica and pipeline modes using the same prompts and token limits. Report TTFT, decode tokens/s, aggregate throughput, p50/p95 latency, peak RSS, CPU quota and network bytes.

A passing contract suite qualifies the metadata, routing and gateway code. It does not yet qualify a production LLM service or a distributed inference speedup.
