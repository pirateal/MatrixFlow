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


## HyperCloud multi-agent collaboration milestone — 2027-01-02

**Verified run:** [53154909204](https://github.com/pirateal/MatrixFlow/actions/runs/53154909204) — SUCCESS.

The workflow ran two independent Ubuntu 24.04 GitHub-hosted VMs concurrently, each with a local Ollama model and an agent loop:

- **Alpha:** Qwen3.5 4B.
- **Beta:** Gemma3 1B.
- Both inspected their own runner environment and exchanged four model-generated messages through the MatrixFlow Runner Bus issue [#526](https://github.com/pirateal/MatrixFlow/issues/526), correlated by run ID.
- All three workflow jobs passed: model/replica contract tests, Alpha dialogue, and Beta dialogue.
- The agents proposed a streaming large-text analysis utility, negotiated memory/performance acceptance criteria, and identified resource and persistence constraints.

### What this proves

Two independent ephemeral runner VMs can run separate local language models and coordinate a multi-turn engineering discussion through the current GitHub issue mailbox. The successful job logs and run-correlated comments are the evidence. The runner inventory is self-reported by Alpha from its actual environment; it reported x86_64, four logical CPUs, about 15 GiB RAM, about 14 GiB available, 3 GiB swap, and a 145 GiB root filesystem with about 79 GiB available.

### Explicit limits

This milestone does **not** establish persistent HyperCloud nodes, a private or authenticated node-to-node network, direct SSH/SCP, durable local runner files, autonomous safe code execution, or a distributed inference speedup. GitHub issue comments are a public repository mailbox, not a private transport. GitHub-hosted runner files disappear after the job. SSH/SCP was not enabled because the hosted runners are ephemeral and do not provide an inbound SSH service. Model-generated proposals are suggestions, not validated engineering decisions. In particular, Alpha's pandas/VADER/Docker proposal and Beta's try/except suggestion were not implemented or benchmarked; the try/except does not solve memory pressure.

### Reproduction / continuation checkpoint

- Repository: `pirateal/MatrixFlow`
- Branch: `matrixflow-hypercloud-distributed-ai-v1` (isolated; `main` untouched)
- Workflow: `.github/workflows/matrixflow-hypercloud-ai-inference.yml`
- Agent mailbox: issue [#526](https://github.com/pirateal/MatrixFlow/issues/526)
- Successful run: [53154909204](https://github.com/pirateal/MatrixFlow/actions/runs/53154909204)
- Workflow behavior: contract tests plus an Alpha/Beta matrix; Alpha uses `qwen3.5:4b`, Beta uses `gemma3:1b`; each runs a local Ollama API and a Python dialogue client. The mailbox uses a unique `hypercloud-agent-dialogue:<run_id>` marker and paginated comment retrieval.
- Required permissions: contents read; the dialogue job receives issue write permission through its job-scoped GitHub token.
- Prerequisite: Ollama model pulls must be available on the hosted runners. The run does not preserve runner-local model caches.

### Next stage: controlled collaborative programming

Proceed from discussion to a bounded code-review loop, not unrestricted agent autonomy:

1. Alpha proposes a small standard-library-only Python program and sends the complete source plus a SHA-256 digest as a run-correlated mailbox message.
2. A controller validates message size, digest, Python syntax, and a narrow allowed-file contract. Treat model output as untrusted data.
3. Execute only inside a disposable, unprivileged sandbox with no secrets, no network, a temporary working directory, resource limits and a hard timeout. Do not run arbitrary shell commands or grant repository write credentials to the model process.
4. Beta independently reviews the source and test results, then proposes specific changes. The controller applies only bounded, reviewable changes and reruns deterministic tests.
5. Preserve source, test output, resource measurements, model identities, prompts, and run IDs as GitHub Actions artifacts and a versioned report. Never merge to `main` without explicit user approval.

The first coding task should be a streaming text-analysis utility with a deliberately simple, documented lexicon baseline. Do not assume VADER, pandas, Docker, or external packages are installed. Test correctness on fixtures first; benchmark a generated large file separately. Measure peak RSS and elapsed time rather than accepting model-invented performance targets. The 300 MB / 45 second / 140 MB proposal is an experiment target, not a result or guaranteed threshold.

### Operating rules carried forward

- Keep all work on this isolated branch; never merge to `main` without explicit approval.
- Reuse MatrixFlow's existing control plane, Runner Bus, authenticated service routes, overlay and distributed storage; avoid parallel infrastructure.
- Treat issue-comment transport as a temporary coordination bridge only. The networking priority remains internal authenticated bidirectional communication, reconnect, discovery, route registration, controller failover and durable queues; external Cloudflare exposure comes later.
- Keep Ubuntu x86-64 and ARM64 compatibility in view for the eventual persistent HyperCloud nodes. The current dialogue qualification used Ubuntu x86-64 runners only.
- Do not claim SSH/SCP, private networking, persistence or safe autonomous execution until separately implemented and tested.


## First shared engineering task baseline — 2027-01-02

Following the successful two-agent dialogue, added a deterministic standard-library streaming text/sentiment baseline:

- `experiments/hypercloud/ai_inference/stream_sentiment.py`
- `experiments/hypercloud/test_ai_agent_collaboration.py`
- `experiments/hypercloud/ai_inference/STREAM_SENTIMENT_BASELINE.md`

The implementation reads fixed-size chunks, bounds its carry buffer by fragmenting oversized unpunctuated input, emits JSONL records, and uses a tiny explicit lexicon. It deliberately avoids pandas, VADER and third-party dependencies. It is a test fixture, not a production sentiment model. Five deterministic tests cover cross-chunk sentence boundaries, bounded fragments, scoring, file-to-JSONL behavior and invalid limits.

Push-triggered qualification: [run 53156379526](https://github.com/pirateal/MatrixFlow/actions/runs/53156379526). The contract/control-plane job completed successfully; at the time this note was added, both model dialogue jobs were still running. Do not mark the overall run successful until all three jobs finish. This baseline was written as a controlled engineering reference; it is not claimed to be agent-generated. The next step is to have Alpha propose an alternative, have Beta review it independently, and compare both against this deterministic baseline under sandboxed execution.
