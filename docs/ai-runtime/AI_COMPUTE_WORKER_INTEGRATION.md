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

The scheduler continues to use the existing capability, active/standby, initial-worker affinity, lease-token and promotion rules. The AI qualification also checks that all workers have the same non-empty model digest before accepting the AI task.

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

| Workers | Architecture | Intended pool role |
|---|---|---|
| pool-worker-1 through pool-worker-4 | Ubuntu x86-64 | Four active |
| pool-worker-5 through pool-worker-8 | Ubuntu ARM64 | Four warm standbys |

The workflow stages admission: ARM workers wait 60 seconds after model preparation so the x86 workers can fill the active slots first. The controller verifies the resulting 4+4 architecture composition rather than assuming runner start order.

Each runner installs Ollama 0.40.26 and downloads `qwen3:0.6b` (the Q4_K_M model profile, approximately 522 MB on the runner). Its local preflight verifies that Ollama returns non-empty generated content and a positive generation-token count; the controller's later AI task uses a separate exact verifier token.

The controller then:

1. Verifies all eight workers are registered and all advertise `ai.chat`.
2. Confirms all workers report the same Ollama model digest.
3. Leases an AI chat task to one selected x86 active worker.
4. Deliberately disconnects that worker after it claims the task, leaving its lease incomplete.
5. Detects the missed heartbeat, promotes an ARM64 standby and requeues the abandoned lease.
6. Requires the promoted ARM worker to run the AI task and return a verifier token.
7. Submits a second FP4 vector operation through the compiled C11 64-lane LUT2 kernel and verifies its packed-result SHA-256 digest and reported engine.
8. Records which worker ran each task, retry count, model revision, token metrics, pool state and FP4 digest.

This tests mixed-architecture model availability and real task recovery. It does not claim that ARM and x86 inference have equal performance.

## Why this first uses Qwen3 0.6B

This is a low-cost integration model, not the final MatrixFlow agent model. The official Ollama library lists the `qwen3:0.6b` tag at approximately 523 MB and documents the `/api/chat` endpoint. That makes it suitable for provisioning across all eight workers while testing routing and failover.

The separately qualified agent reference remains:

**Ling-3.0-tiny:8b + Ollama + OpenCode.**

That combination achieved 31.87 generated tokens/s on a four-vCPU x86 runner, passed a native function-call check and an independently verified OpenCode read/write/shell task, and successfully restored the same OpenCode session on a replacement runner. It is the advanced agent candidate; this branch first makes model inference an authenticated, schedulable MatrixFlow worker service.

## Initial integration observations — 31 December 2026

- The scheduler/worker/transport unit suite passed on the integration branch after correcting the standby test fixture to use a true 1-active/1-standby pool.
- A full eight-runner cohort successfully installed Ollama, downloaded the 522 MB `qwen3:0.6b` model and passed its local inference preflight on all four x86-64 and all four ARM64 workers.
- That cohort did **not** complete pool registration: the controller failed to extract the Quick Tunnel hostname because the shell regex had an over-escaped dot. The hostname regex has been corrected to the existing hardware-pool workflow's pattern. The older workers were still waiting for rendezvous when this note was updated, so the overall integration was not yet a pass.
- The new native FP4 kernel was independently compiled with `-Wall -Wextra -Werror` and checked against scalar modulo-16 addition for lengths 0, 1, 2, 63, 64, 65, 127, 128, 129, 257, 4,096 and 65,536, plus null-pointer and invalid-value guards. This local test passed. The integration workflow repeats the build on hosted x86-64 and ARM64 runners.
- The next full-run gate verifies the corrected rendezvous, x86 active/ARM standby composition, a dropped x86 AI lease recovered by a promoted ARM worker, then a compiled FP4 operation.

## Current evidence and next gates

Earlier independently verified components:

- Eight-worker active/standby pool, task retry and controller replacement: [run 52911615011](https://github.com/pirateal/MatrixFlow/actions/runs/52911615011).
- Ling/OpenCode model and cross-runner session qualification: [model run 52765584326](https://github.com/pirateal/MatrixFlow/actions/runs/52765584326), [session handover run 52766819183](https://github.com/pirateal/MatrixFlow/actions/runs/52766819183).
- FP4 bit-sliced fabric on x86-64 and ARM64 and asynchronous RTL simulation/synthesis: [research run 52927711736](https://github.com/pirateal/MatrixFlow/actions/runs/52927711736).

This branch adds unit coverage for:

- Ollama capability discovery and exact model digest.
- AI request bounds and loopback-only endpoint policy.
- AI chat result and timing extraction.
- Capability-aware AI task leasing and promoted-standby recovery.
- Portable compiled C FP4 LUT2 kernel execution at 64-lane boundaries.
- Retention of the existing Python FP4 fallback when the native library is absent.

The worker's `MATRIXFLOW_FP4_LIBRARY` environment variable selects the shared library. Inventory reports whether `c-lut2-bitsliced64` was loaded or the Python reference is active. The controller refuses the qualification unless every worker loaded the native kernel, then verifies the returned FP4 result identifies that engine.

The next promotion gates are:

1. Pass the eight-runner AI chat + x86-to-ARM64 failover + compiled FP4 integration workflow.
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
