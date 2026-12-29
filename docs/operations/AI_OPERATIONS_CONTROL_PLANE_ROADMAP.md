# MatrixFlow AI Operations Control Plane Roadmap

**Status:** implementation plan opened 2026-12-30  
**Branch:** `matrixflow-ops-ai-control-plane-v1`  
**Base:** ingress qualification commit `802323e0b19ca17f5be1d02467e5301ed231a2bd`

## Design objective

Evolve the Operations Console from a static/read-only observer into a secure multi-machine control room for MatrixFlow workers and AI services. The dashboard is an operator surface; it is not the worker transport itself. Browser requests must terminate at a controller API, which authorizes and audits each operation before forwarding a bounded message over the existing authenticated MatrixFlow transport.

The public dashboard ingress is only a browser bootstrap/edge path. It must never expose worker RPC, model endpoints, shell access, secrets, raw private addresses, or administrative APIs without operator authentication. Internal worker communication remains on the authenticated MatrixFlow overlay.

## First issue: dashboard controls

The current `index.html` is a static prototype. Its navigation buttons only switch visible pages. The page advertises read-only mode, and `telemetry_agent.py` deliberately implements only `GET /healthz` and `GET /api/v1/status`; it rejects no commands because it has no command routes at all. The Linux workspace page is also an explanatory placeholder. A visible navigation item is not an implemented operation.

Before adding controls, define a browser/API contract and make each interactive element report one of: pending, succeeded with a result, rejected by policy, or failed with a useful error. Never show success merely because a click was received.

## Architecture

```
Operator browser
  | HTTPS + operator identity / CSRF protection
  v
Operations Console (static UI)
  | same-origin /api/v1/*
  v
Controller API + policy engine + append-only audit journal
  | authenticated MatrixFlow Mux; bounded typed messages
  +-------------------+-------------------+
  v                   v                   v
Worker agents       Model agents        Media agents
CPU / cache         OpenAI-compatible   STT / TTS
FP4 / tasks         model adapters      audio pipelines
```

The controller is the only component allowed to translate operator intent into worker requests. Workers never trust a browser-supplied worker ID, command, model path, or arbitrary argument. Each action is checked against an explicit capability grant, worker state, request schema, expiry, and idempotency key.

## Delivery stages

### Stage 0 — baseline and dashboard milestone

- [x] Static Operations Console and temporary public ingress qualification harness exist.
- [x] Local dashboard/component preflight passes in the latest recorded qualification attempt.
- [x] User confirmed that they successfully opened and used the dashboard through the external route (operator-observed milestone, 2026-12-30).
- [ ] Identify and fix the specific non-working dashboard control; add a browser-level regression test.
- [ ] Replace demo topology labels with an unmistakable LIVE / DEMO / STALE state for every data panel.
- [ ] Record the external route as a user-confirmed use milestone, not as a permanent-hosting claim. Temporary runner URLs expire.

### Stage 1 — truthful live multi-machine telemetry

- [ ] Worker registration, heartbeat, lease expiry, architecture, capabilities and link state flow from the authenticated overlay into a controller-owned registry.
- [ ] Dashboard shows actual discovered workers only; demo workers are never mixed into live inventory.
- [ ] Display last-seen time and stale/offline transitions; show x86_64 and aarch64 distinctly.
- [ ] Feed measured transport byte counters into flow visualisation; label units and sampling windows.
- [ ] Expose safe read-only APIs: `GET /api/v1/status`, `GET /api/v1/workers`, `GET /api/v1/services`, `GET /api/v1/events`, `GET /api/v1/capabilities`.
- [ ] Add deterministic fixture tests and a multi-worker integration test over the existing authenticated Mux.

### Stage 2 — operator action API (small, safe vertical slice)

- [ ] Introduce controller API separately from the current read-only telemetry file bridge.
- [ ] Require authenticated operator identity; use short-lived sessions, CSRF protection for cookie auth, request size limits and rate limits.
- [ ] Use typed, allowlisted actions only. Initial actions: refresh inventory, request worker health probe, and submit a bounded diagnostic task. No arbitrary shell, Python, filesystem, SSH, or raw model endpoint proxy.
- [ ] Every request includes an idempotency key, target capability, deadline and schema-versioned payload.
- [ ] Audit accepted, rejected, dispatched, completed, timed-out and cancelled states, with secret and private-address redaction.
- [ ] Dashboard controls display pending/result/error states and cannot optimistically claim success.
- [ ] Add role/capability checks and negative tests for unauthenticated, malformed, replayed and unauthorized requests.

### Stage 3 — AI model fleet and tool calling

- [ ] Register each model-serving process as a service attached to a worker: endpoint protocol, model ID, quantization, context size, modalities, tool-call support, memory use and measured tokens/s.
- [ ] Keep model servers bound to loopback or private interfaces; route requests through an authenticated model adapter, never a public unauthenticated inference port.
- [ ] Add a model router with explicit selection policies: local CPU, GPU-capable host if present, remote worker, latency/capability and resource budget.
- [ ] Normalize OpenAI-compatible chat/tool-call requests and responses; validate tool names and JSON schemas centrally.
- [ ] Tool execution is performed by MatrixFlow's permissioned tool broker, not by the model process. Default tools are read-only; mutating tools require explicit grants and operator approval.
- [ ] Test at least two independent model endpoints on separate machines, including reconnect, timeout, partial response and malformed tool-call handling.

### Stage 4 — mixture-of-experts experiments

- [ ] Treat MoE as an experiment, not an assumption that distributing a model across machines will be faster.
- [ ] Compare (A) one local quantized model, (B) independent model replicas behind a router, (C) expert-per-worker routing, and (D) any supported tensor/pipeline parallel implementation.
- [ ] Record exact model/revision, quantization, tokenizer/template, context, CPU architecture, RAM, cache topology, thread count, network RTT/bandwidth, prompt tokens, output tokens, TTFT, decode tokens/s, total latency and peak memory.
- [ ] Measure routing overhead and network transfer separately from compute. Keep a local single-host baseline.
- [ ] Do not call independent replicas "distributed MoE"; true MoE requires router/gating and expert dispatch consistent with the model architecture.

### Stage 5 — speech services

- [ ] Register speech-to-text (STT) and text-to-speech (TTS) as separate typed services with model/version, language, sample rate, audio format, latency and resource metadata.
- [ ] Start with file-based short audio jobs and explicit size/duration limits; add streaming only after cancellation/backpressure tests.
- [ ] Keep audio bytes on authenticated internal channels or local storage; do not put audio in public telemetry or audit logs.
- [ ] Add a speech pipeline: audio input -> STT -> text/agent -> approved tool broker -> response text -> TTS -> audio output.
- [ ] Test partial transcripts, noisy input, timeout, cancellation, output playback format and CPU/RAM load on x86_64 and aarch64 where supported.

### Stage 6 — OpenCode integration

- [ ] Run OpenCode as an operator-launched coding client or isolated agent service on a designated runner; connect it to a MatrixFlow model endpoint through the supported provider/API interface.
- [ ] Start with repository read/search and patch proposal. Do not give an agent unrestricted runner shell or credentials.
- [ ] Route tasks through a job broker with repository/branch allowlists, timeouts, CPU/RAM limits, artifact capture and auditable approval.
- [ ] Require human approval before pushes, workflow dispatches that affect external services, secrets use, destructive operations or any merge.
- [ ] Preserve branch isolation; never merge to `main` without explicit user approval.
- [ ] Compare OpenCode with the existing MatrixFlow agent-network tool broker; avoid duplicating policy and audit layers.

### Stage 7 — operations console experience

- [ ] Add pages for workers, models, agent jobs, audio services, queues, audit events and resource telemetry.
- [ ] Add safe action buttons with clear confirmation for disruptive actions.
- [ ] Add job progress, logs with redaction, cancellation, retry and artifact links.
- [ ] Add operator authentication before enabling any control API behind external ingress.
- [ ] Keep public status view and authenticated control plane separable; use Cloudflare Access or equivalent identity-aware protection for operator actions.

## Acceptance criteria

A feature is complete only when its code, tests, documentation and measured run agree. For every control:
1. A browser action reaches the intended same-origin API.
2. Authentication and capability policy are checked server-side.
3. The controller dispatches a typed request over authenticated internal transport.
4. The target worker returns a correlated result.
5. The dashboard displays the real terminal state.
6. Audit evidence records the operation without leaking credentials.

For every model/media service:
1. The service registers with truthful capability metadata.
2. A health request and one real inference/transcription/synthesis request succeed.
3. Timeouts and disconnects fail safely.
4. The benchmark includes a local baseline and reports resource/network overhead.

## Engineering constraints

- CPU-first and x86_64 + aarch64 compatibility remain priorities.
- MatrixFlow is not a package; describe its components as a fabric/runtime/architecture.
- Keep public ingress separate from authenticated internal routing.
- Do not use Tailscale.
- Do not expose raw shell, model endpoints, tokens, private IPs or unredacted logs.
- Keep changes on feature branches. Never merge to `main` without explicit approval.


## Initial implementation candidates

These are candidate adapters to benchmark on the actual x86_64 and aarch64 workers, not preselected winners:

- **LLM serving:** retain the existing Ollama and llama.cpp experiments. Normalize both behind an OpenAI-compatible MatrixFlow model gateway. OpenCode supports custom OpenAI-compatible providers and has built-in discovery paths for Ollama, LM Studio and vLLM; configure it to reach the gateway rather than exposing every worker endpoint directly. Reference: https://opencode.ai/docs/providers/ and https://opencode.ai/docs/models/
- **STT:** start with `whisper.cpp` as the CPU-first cross-architecture baseline. It provides x86 AVX and ARM NEON paths, CPU inference and quantized models. Compare against `faster-whisper` only where its CTranslate2 runtime is suitable. References: https://github.com/ggml-org/whisper.cpp and https://github.com/SYSTRAN/faster-whisper
- **TTS:** start with Piper for a small CPU-oriented baseline; compare Kokoro-82M as a higher-quality/larger alternative. Keep model/voice assets local to the worker and measure realtime factor, startup time and memory. References: https://tderflinger.github.io/piper-docs/guides/usage/ and https://github.com/NVIDIA/kokoro
- **Tool calling:** a model's advertised tool capability is only metadata. Run a real schema-constrained tool-call round trip through MatrixFlow's broker and record the exact model/template/runtime. OpenCode's own tools and MatrixFlow's tools must remain separate permission domains.

The first MoE comparison should distinguish four architectures: one model on one host; replicated full models with request routing; model-native expert routing across workers; and any tensor/pipeline-parallel implementation supported by the runtime. Only the third is a true expert-sharded MoE. Include network overhead and a single-host baseline in every result.


## Hardware-reserved service swarm — Ollama is a first-class runtime

Ollama is an explicitly supported model-serving runtime alongside llama.cpp and other adapters. It is not a replacement for the MatrixFlow scheduler or policy broker.

### Placement model

The controller maintains a resource inventory for each worker:
- CPU topology: logical CPUs, physical cores, SMT siblings, NUMA nodes and cache hierarchy/capacity where discoverable.
- Memory: total/available RAM, configured service budget and observed peak resident memory.
- Accelerators: GPU type, VRAM, backend/runtime and current allocation where available.
- Architecture/OS, network RTT/bandwidth, worker health, lease expiry and service capabilities.
- Existing reservations and unallocated headroom.

A service placement is a durable lease over a worker resource allocation, not just a label. A placement record contains service ID, worker ID, runtime, CPU set, memory budget, optional accelerator allocation, concurrency limit, model residency policy, priority, expiry/renewal, health and failover policy.

### Reservation guarantees and limits

- The scheduler must reject an allocation that overlaps another managed exclusive CPU set or exceeds the worker's available memory budget.
- On Linux, enforce CPU sets and memory limits with cgroup v2/systemd resource controls. Verify effective CPU sets at runtime; CPU affinity by itself is not an exclusive reservation.
- Reserve physical cores rather than arbitrary SMT siblings when isolation is required. Keep IRQs, kernel housekeeping and OS services out of latency-critical cores where the host permits.
- Memory limits are hard ceilings, not promises that the process will have that much free memory. Keep host/OS headroom and avoid overcommit.
- Ollama settings such as `OLLAMA_MAX_LOADED_MODELS`, `OLLAMA_NUM_PARALLEL`, `OLLAMA_MAX_QUEUE` and `OLLAMA_KEEP_ALIVE` are managed per service based on the assigned memory budget and latency objective. Model residency must be monitored, not assumed.
- For GPU services, reserve VRAM and verify the runtime's actual device placement. CPU affinity cannot reserve GPU resources.
- A service can have a dedicated machine (strongest isolation), dedicated physical cores on a shared machine, or a best-effort shared placement. The dashboard must show which guarantee level applies.
- The scheduler cannot promise absolute compute speed: thermal throttling, firmware, kernel activity, memory bandwidth, cache sharing, storage and network contention remain measurable factors. State the guarantee precisely as resource reservation/isolation, not guaranteed tokens per second.

### Initial service classes

| Service class | Preferred placement | Isolation policy |
|---|---|---|
| Ollama LLM inference | Dedicated worker where possible | Reserved cores, RAM budget, bounded parallelism, warm model policy |
| OpenCode agent | Separate control/agent worker | Small bounded CPU/RAM pool; tool calls go through broker |
| STT (Whisper) | Dedicated CPU worker | Reserved cores and bounded audio-job queue |
| TTS (Piper/Kokoro) | Dedicated CPU worker | Reserved cores, bounded synthesis queue |
| MatrixFlow FP4/cache workloads | Cache-characterized worker | Physical-core/cache locality; avoid colocating noisy inference by default |
| Controller/router | Small reliable host or reserved cores | High priority, low resource budget, warm standby |

This table is a placement policy proposal, not a claim that all services are deployed.

### Ollama runtime adapter

The Ollama adapter should:
1. Discover the local Ollama version, `/api/tags`, `/api/ps` and `/api/version` on the worker itself.
2. Report model name/digest, size, quantization, family, parameter count, context configuration, loaded state and GPU/CPU residency where available.
3. Use `/api/chat` and `/api/generate` for inference through the authenticated model gateway; never expose port 11434 publicly.
4. Set per-host `OLLAMA_MAX_LOADED_MODELS`, `OLLAMA_NUM_PARALLEL`, `OLLAMA_MAX_QUEUE` and keep-alive policy according to the measured budget. Do not blindly raise parallelism: context/KV memory grows with concurrent requests.
5. Test actual structured tool calls with the exact model template and runtime; advertise tool support only after a successful broker round trip.
6. Support drain, model unload, warm-up, health, bounded request timeout and cancellation where the runtime/API supports it.
7. Keep the Ollama model store local to its worker unless an explicit shared-storage experiment is approved; do not make network filesystem latency a hidden inference dependency.

### Scheduler acceptance tests

- Two services cannot receive overlapping exclusive CPU sets.
- A request that exceeds free CPU/RAM/VRAM is rejected or queued, never silently overcommitted.
- Restart/reboot restores the intended systemd/cgroup allocation and reports the effective allocation.
- A worker loss expires its leases; failover is only assigned to a worker with real spare capacity.
- A model service is not marked ready until the model is loaded and a small real inference health probe succeeds.
- Measure baseline and reserved execution: CPU pressure, context switches, cache misses where counters are available, memory pressure, p50/p95 latency, throughput, temperature/throttling and network overhead.
- Compare dedicated-host, dedicated-core and shared best-effort placements to quantify the benefit of isolation.
