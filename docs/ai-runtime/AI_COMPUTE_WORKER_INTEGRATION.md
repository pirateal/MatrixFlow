# MatrixFlow AI Compute Worker Integration

**Branch:** `matrixflow-ai-compute-worker-v1`  
**Status:** integration implementation and automated qualification in progress  
**Base:** `matrixflow-ai-acceleration-research-v1`  
**Main:** unchanged; no merge performed

## Decision

Use the existing MatrixFlow authenticated hardware pool as the execution fabric, then add inference as an optional worker capability:

- `system.inspect`: read-only hardware inventory.
- `fp4.vector_add`: existing bounded FP4 operation.
- `ai.chat`: bounded local inference through Ollama's loopback HTTP API.

Do not create a second network fabric or expose model servers directly. The worker advertises `ai.chat` only when its configured model is present on its local Ollama service. The scheduler leases AI tasks only to registered workers that advertise that capability.

## What is integrated

### Local model execution

`experiments/hardware_pool/worker.py` contains the optional Ollama adapter.

Configuration:

- `MATRIXFLOW_OLLAMA_URL=http://127.0.0.1:11434`
- `MATRIXFLOW_OLLAMA_MODEL=qwen3:0.6b`

Only HTTP loopback endpoints are accepted. A non-loopback endpoint is rejected so a task prompt cannot be used to turn a worker into an arbitrary HTTP client.

The initial task contract is deliberately narrow:

- One user prompt of at most 8 KiB.
- Optional system message of at most 2 KiB.
- Maximum generation of 128 tokens.
- Fixed temperature zero.
- No caller-supplied endpoint, model name, runtime options, native tool schema, shell command or executable.
- Ollama response includes model identity, model digest, token counts, generation duration, measured token rate and a SHA-256 digest of the returned text.

AI output is untrusted data. It is returned as a result and is not automatically executed as a command or tool call.

### Model identity and routing

Each worker inventories its local Ollama model digest. The controller requires all eight workers to advertise `ai.chat` and to have the same non-empty model digest before testing the AI task.

The pool manager now returns task requirements with each lease. This allows the worker to apply test-only lease controls without inserting orchestration metadata into an AI prompt.

The scheduler continues to use the existing capability, active/standby, initial-worker affinity, lease-token and promotion rules.

### Existing network and persistence

The integration reuses:

- `experiments/hardware_pool/pool_fabric.py`
- `experiments/hardware_pool/pool_manager.py`
- The authenticated reverse-link, pinned TLS and multiplexed control stream.
- The existing SQLite lease and recovery state machine.
- Existing runner rendezvous on GitHub issue #526.

No new public worker listener, arbitrary shell channel, peer port-forward or separate network overlay is introduced.

## End-to-end qualification

Workflow: `.github/workflows/matrixflow-ai-compute-pool.yml`

The workflow provisions eight independent hosted workers:

| Workers | Architecture | Pool role on admission |
|---|---|---|
| pool-worker-1 through pool-worker-4 | Ubuntu x86-64 | Four active |
| pool-worker-5 through pool-worker-8 | Ubuntu ARM64 | Four warm standbys |

Each runner installs Ollama and downloads `qwen3:0.6b` (the small Q4_K_M model profile, approximately 523 MB in the Ollama library). It first proves that the local API can generate a required readiness token, then registers with the MatrixFlow controller.

The controller then:

1. Verifies all eight workers are registered and all advertise `ai.chat`.
2. Confirms all workers report the same Ollama model digest.
3. Leases an AI chat task to one selected x86 active worker.
4. Deliberately disconnects that worker after it claims the task, leaving its lease incomplete.
5. Detects the missed heartbeat, promotes an ARM64 standby and requeues the abandoned lease.
6. Requires the promoted ARM worker to run the AI task and return a verifier token.
7. Submits a second FP4 vector operation and verifies its packed-result SHA-256 digest.
8. Records which worker ran each task, retry count, model revision, token metrics, pool state and FP4 digest.

This tests mixed-architecture model availability and real task recovery. It does not claim that ARM and x86 inference have equal performance.

## Why this first uses Qwen3 0.6B

This is a low-cost integration model, not the final MatrixFlow agent model. The official Ollama library lists the `qwen3:0.6b` tag at approximately 523 MB and documents the `/api/chat` endpoint. That makes it suitable for provisioning across all eight workers while testing routing and failover.

The separately qualified agent reference remains:

**Ling-3.0-tiny:8b + Ollama + OpenCode.**

That combination achieved 31.87 generated tokens/s on a four-vCPU x86 runner, passed a native function-call check and an independently verified OpenCode read/write/shell task, and successfully restored the same OpenCode session on a replacement runner. It is the advanced agent candidate; this branch first makes model inference an authenticated, schedulable MatrixFlow worker service.

## Current evidence and next gates

Earlier independently verified components:

- Eight-worker active/standby pool, task retry and controller replacement: [run 52911615011](https://github.com/pirateal/MatrixFlow/actions/runs/52911615011).
- Ling/OpenCode model and cross-runner session qualification: [model run 52765584326](https://github.com/pirateal/MatrixFlow/actions/runs/52765584326), [session handover run 52766819183](https://github.com/pirateal/MatrixFlow/actions/runs/52766819183).
- FP4 bit-sliced fabric on x86-64 and ARM64 and asynchronous RTL simulation/synthesis: [research run 52927711736](https://github.com/pirateal/MatrixFlow/actions/runs/52927711736).

This branch adds unit coverage for:

- Ollama capability discovery and model digest.
- AI request bounds and loopback-only endpoint policy.
- AI chat result and timing extraction.
- Capability-aware AI task leasing and promoted-standby recovery.
- Retention of the existing FP4 worker capability.

The next promotion gates are:

1. Pass the eight-runner AI chat + ARM failover + FP4 integration workflow.
2. Add a model profile for the proven Ling/OpenCode agent, starting with x86 active/standby placement.
3. Move session export/import into MatrixFlow's durable, authenticated state-transfer path.
4. Add queue-level admission limits, model memory/context budgets and per-model worker concurrency.
5. Compare Ollama with the pinned llama.cpp server on identical prompts, thread counts and model digests.
6. Re-run the matched F16/Q8/Q4 KV-cache test on x86 and ARM.
7. Integrate BitNet I2_S only after its upstream submodule build issue and real inference path pass on both architectures.
8. Keep MatrixFlow low-rank and INT4 neural representations behind accuracy and speed selectors; prior real-checkpoint experiments did not yet establish a general acceleration.

## Interpretation boundary

This branch integrates a tested CPU inference runtime into the MatrixFlow worker control plane. It does not split one autoregressive model's layers across eight CPUs. Each worker currently executes a complete local model request; MatrixFlow distributes independent requests and recovers abandoned tasks.

True multi-host model sharding is a later, separate experiment. The previous four-runner llama.cpp RPC attempt failed during Cloudflare hostname resolution before inference, so it is not treated as a successful distributed-model result.
