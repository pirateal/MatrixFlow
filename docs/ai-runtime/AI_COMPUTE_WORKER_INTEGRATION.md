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

## Live cohort recovery result — 31 December 2026

A first complete AI task recovery was achieved using the existing eight-runner cohort after its original controller bootstrap failed:

- Replacement controller run: [52933857588](https://github.com/pirateal/MatrixFlow/actions/runs/52933857588) — **success**.
- All eight original x86-64 and ARM64 workers authenticated over the existing pinned-TLS MatrixFlow reverse-link.
- All eight worker jobs in the original run completed successfully after the replacement controller attached.
- The workers had already passed local Ollama smoke inference and reported the same Qwen3 0.6B model digest.
- An AI task was initially leased to `pool-worker-2`, deliberately abandoned after claim, then completed by promoted `pool-worker-1` on the second attempt.
- The model returned the exact `MATRIXFLOW_AI_READY` verifier token.
- Measured on the recovered request: 5 generated tokens, 44.43 tokens/s, model digest `7df6b6e09427a769808717c0a93cadc4ae99ed4eb8bf5ca557c90846becea435`.
- A subsequent 257-cell FP4 vector addition completed and matched its expected SHA-256 digest.

**Important scope:** this rescue used the original Python FP4 reference worker and the original admission order. Both the initial and promoted AI workers were x86-64. It proves authenticated eight-worker attachment, real local model execution and abandoned AI-lease recovery, but it does not yet prove cross-architecture failover or native C FP4 execution.

The strict follow-up now requires four x86-64 active workers, four ARM64 standby workers, identical model digests, the compiled C LUT2 kernel on all eight workers, AI lease recovery specifically to ARM64, and separate FP4 jobs on both architectures.

## Controller admission correction

The first strict run revealed a handshake timing deadlock: the bridge waited for the entire eight-worker roster before sending any worker a welcome frame, while ARM jobs intentionally waited 60 seconds before joining so x86 workers could fill the active capacity. The first x86 workers consequently timed out before the ARM standby jobs arrived.

The bridge now sends a welcome and starts the worker's MuxTunnel immediately after that worker authenticates. The separate cohort-ready event remains set only when all eight authenticated workers are present. Direct peer/vport route opens retain an all-peers-ready barrier. This separates transport admission from task-scheduling readiness and lets the hardware pool fill active and standby capacity incrementally.

The existing two-worker bidirectional test is updated to connect worker-01 first, verify that it is welcomed while the roster is incomplete, then connect worker-02 and complete four route streams. This test is included in the worker integration preflight.

## Strict eight-worker qualification — complete success — 31 December 2026

Run [52937075828](https://github.com/pirateal/MatrixFlow/actions/runs/52937075828) completed successfully. All ten jobs passed: the preflight, controller, and all eight workers.

Verified from the controller and individual worker logs:

- Four x86-64 workers registered as active: `pool-worker-1` through `pool-worker-4`.
- Four ARM64 workers registered as standby: `pool-worker-5` through `pool-worker-8`.
- All eight reported `ai.chat`, `fp4.vector_add`, and `system.inspect` capabilities.
- All eight reported the same Qwen3 0.6B model digest: `7df6b6e09427a769808717c0a93cadc4ae99ed4eb8bf5ca557c90846becea435`.
- All eight built and loaded the native C `c-lut2-bitsliced64` FP4 engine on their own architecture.
- The controller deliberately dropped x86-64 `pool-worker-1` after it claimed the AI task.
- ARM64 `pool-worker-8` was promoted and completed the AI task on attempt 2. Qwen3 returned `MATRIXFLOW_AI_READY`, generating 5 tokens at 83.81 tokens/s.
- Native FP4 vector addition completed on ARM64 worker 8, 257 cells, SHA-256 `b068a3dc1d5688f1672694c116dc74698631c1c353312f1774dc2bca8fcb5171`.
- Native FP4 vector addition completed on x86-64 worker 3, 257 cells, SHA-256 `f7233313f356f23774e8eba4b94191fbd894aef7a3b943144d07e94922560f24`.
- The controller emitted `MATRIXFLOW_AI_COMPUTE_POOL_PASS`; the final pool state was 4/4 active online and 3/4 standby online because one ARM standby had been promoted.

The dropped x86 worker completed its intentional fault-injection exit cleanly using MatrixFlow's SHUTDOWN/ACK exchange. Its job passed; no interpreter-abort or daemon-thread finalization failure occurred.

This closes the initial end-to-end qualification gate: distributed CPU-only inference, architecture-specific native FP4 execution, authenticated worker registration, deterministic 4+4 placement, and x86-to-ARM task recovery have all passed in one eight-runner workflow.

## Deterministic architecture admission correction — 31 December 2026

The second full run [52936226874](https://github.com/pirateal/MatrixFlow/actions/runs/52936226874) verified that the multiplexer shutdown fix worked: all eight worker jobs completed successfully, including the deliberately dropped x86 worker. The controller then correctly rejected the pool because ARM workers had registered early enough to take some active slots:

`active=['aarch64', 'x86_64'] standby=['aarch64', 'x86_64']`.

The earlier 60-second ARM delay was not a reliable admission policy. Runner startup and model-pull timing can vary, so an ARM node can still arrive before all x86 nodes.

The pool manager now supports an optional `preferred_active_architecture` policy:
- Default is `None`, preserving architecture-neutral admission for all existing pool uses.
- The AI cross-architecture qualification sets `preferred_active_architecture="x86_64"`.
- During initial formation, nonpreferred architectures fill standby slots and do not get promoted merely because preferred x86 workers have not arrived yet.
- Once a preferred active worker is actually marked offline, any online standby architecture may be promoted. Thus ARM64 remains eligible for real x86-to-ARM failover.

Added tests cover ARM-first registration followed by x86 active-slot fill, plus the existing AI task's x86 lease recovery on a promoted ARM standby under the preferred-architecture policy.

Preflight run [52936972282](https://github.com/pirateal/MatrixFlow/actions/runs/52936972282): **success**. All 36 hardware-pool tests passed, including the new admission-order and promoted-ARM recovery tests; native C FP4 build, transport tests and bridge regressions also passed.

**Next gate:** repeat the eight-worker end-to-end qualification on the deterministic policy revision. Confirm four x86 active, four ARM standby, ARM promotion after dropped x86 lease, native FP4 checks on both architectures, and all nine workflow jobs successful.

## First complete cross-architecture failover result — 31 December 2026

Eight-worker run [52935653416](https://github.com/pirateal/MatrixFlow/actions/runs/52935653416) reached the controller's strict qualification result:

- All eight workers authenticated; four x86-64 active and four ARM64 standby were registered.
- All eight passed local Qwen3 0.6B inference with identical model digest `7df6b6e09427a769808717c0a93cadc4ae99ed4eb8bf5ca557c90846becea435`.
- All eight compiled and loaded the native `c-lut2-bitsliced64` FP4 kernel.
- The AI task was first claimed by x86-64 `pool-worker-1`, intentionally abandoned, then completed on ARM64 `pool-worker-5` on attempt 2.
- Qwen3 returned verifier token `MATRIXFLOW_AI_READY`; generated 5 tokens at 83.14 tokens/s.
- A 257-cell FP4 vector-add task completed on ARM64 worker 5 with SHA-256 `b068a3dc1d5688f1672694c116dc74698631c1c353312f1774dc2bca8fcb5171`.
- A separate 257-cell FP4 vector-add task completed on x86-64 worker 3 with SHA-256 `f7233313f356f23774e8eba4b94191fbd894aef7a3b943144d07e94922560f24`.
- Controller emitted `MATRIXFLOW_AI_COMPUTE_POOL_PASS`; the 4 active + 3 remaining online standby snapshot was expected after one standby was promoted.

**Qualification nuance:** the controller's end-to-end AI failover and both native FP4 tasks passed, and seven worker jobs passed. The overall GitHub Actions run was nevertheless marked failed because the intentionally dropped x86 worker process hit a Python daemon-thread shutdown race while exiting. Do not report the whole workflow as green.

## Multiplexer shutdown correction

The dropped worker exposed a lifecycle issue: `MuxTunnel.close()` closed the socket but did not join its daemon reader, heartbeat, dispatch, and stream-pump threads. One pump could still print while the Python interpreter was finalizing, producing `_enter_buffered_busy` and exit code 134.

The correction tracks all multiplexer background threads, wakes stream pumps during close, joins the tracked threads within a bounded shutdown window, and makes the pool worker use the existing SHUTDOWN/ACK protocol on its intentional lease-drop path.

The isolated regression [52936316737](https://github.com/pirateal/MatrixFlow/actions/runs/52936316737) passed after this change, including:
- graceful SHUTDOWN/ACK and no remaining tracked multiplexer threads;
- unexpected disconnect callback;
- four concurrent data streams;
- generic all-peer bridge admission;
- incremental hardware-pool admission;
- current and previous worker identity validation.

A second complete eight-worker run [52936226874](https://github.com/pirateal/MatrixFlow/actions/runs/52936226874) was launched on the corrected shutdown implementation. Its final worker and controller results must be checked before marking the full workflow green.

## Bridge admission regression and full preflight — 31 December 2026

The incremental-admission fix is now isolated to `PoolBridgeController`:

- Generic `BridgeController` defaults to `incremental_welcome=False`, retaining its original all-peer welcome barrier.
- `PoolBridgeController` explicitly opts into `incremental_welcome=True`, allowing authenticated worker control sessions to register before the entire 8-node cohort arrives.
- Direct virtual-port peer routes still wait for `self.ready`, which is set only after the full worker roster authenticates.
- Added `experiments/network_node/reverse_tcp_bridge_staggered_admission_test.py` to verify first-worker welcome before the second worker connects, followed by successful bidirectional four-stream transfer after the second peer arrives.
- Restored `reverse_tcp_bridge_test.py` as the unchanged generic all-peer integration test.
- Added `experiments/hardware_pool/test_bridge_admission.py` to assert the generic default and hardware-pool opt-in independently.

Verified GitHub Actions:
- Reverse-link regression run [52935269003](https://github.com/pirateal/MatrixFlow/actions/runs/52935269003): **success**. Both generic all-peer and staggered hardware-pool admission tests passed; worker identity tests and Python compilation passed.
- Full worker preflight run [52935561706](https://github.com/pirateal/MatrixFlow/actions/runs/52935561706): **success**. Pool/transport compilation, native C11 bit-sliced FP4 shared-library build, scheduler/transport/AI unit tests, and both bridge integration tests passed.

Earlier preflight run [52935490836](https://github.com/pirateal/MatrixFlow/actions/runs/52935490836) also passed the complete suite before the explicit bridge-mode constructor tests were added.

The earlier failure [52935103649](https://github.com/pirateal/MatrixFlow/actions/runs/52935103649) used commit `26538d6`, before the generic test was restored. Its failure was a stale test expectation, not a failure of the corrected implementation. Do not use that run as evidence against the current branch state.

**Next live qualification gate:** run the complete eight-worker x86-64/ARM64 pool on the latest passing preflight revision. Require 4 x86 active + 4 ARM standby, identical Qwen3 model digest, native `c-lut2-bitsliced64` on all eight workers, AI lease promotion to ARM64 after dropping an x86 worker, and exact FP4 output digests on both architectures. Do not claim these stricter cross-architecture outcomes until the run's logs and artifacts confirm them.

## Initial integration observations — 31 December 2026

- The scheduler/worker/transport unit suite passed on the integration branch after correcting the standby test fixture to use a true 1-active/1-standby pool.
- A full eight-runner cohort successfully installed Ollama, downloaded the 522 MB `qwen3:0.6b` model and passed its local inference preflight on all four x86-64 and all four ARM64 workers.
- That cohort did **not** complete pool registration: the controller failed to extract the Quick Tunnel hostname because the shell regex had an over-escaped dot. The hostname regex has been corrected to the existing hardware-pool workflow's pattern. The older workers were still waiting for rendezvous when this note was updated, so the overall integration was not yet a pass.
- The new native FP4 kernel was independently compiled with `-Wall -Wextra -Werror` and checked against scalar modulo-16 addition for lengths 0, 1, 2, 63, 64, 65, 127, 128, 129, 257, 4,096 and 65,536, plus null-pointer and invalid-value guards. This local test passed. The integration workflow repeats the build on hosted x86-64 and ARM64 runners.
- The latest full-run gate verifies the corrected rendezvous, independent authenticated-worker admission, x86 active/ARM standby composition, a dropped x86 AI lease recovered by a promoted ARM worker, then compiled FP4 operations on both x86 and ARM.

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
