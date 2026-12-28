# MatrixFlow Autonomous CPU Agent Network

**Status:** Architecture baseline  
**Target branch:** `matrixflow-three-architecture-lab`  
**Platform:** CPU-only Linux workers first; Windows worker support later  
**Architecture:** Hybrid distributed intelligence

## 1. Mission

Build a network of cooperating CPU-hosted language-model agents that can research, write and test software, inspect hardware, run benchmarks, and operate approved tools across MatrixFlow nodes.

The governing separation is:

- **Models propose and reason.**
- **The orchestrator plans, schedules, verifies, and records work.**
- **The permission gateway authorizes actions.**
- **Workers execute only bounded, auditable jobs.**
- **The Hardware Resource Fabric reports measured capabilities and connectivity.**

The model must never receive ambient administrator/root authority. Tool access is explicit, scoped, revocable, and logged.

## 2. Architecture

### 2.1 Control plane

A logically central MatrixFlow Agent Orchestrator owns:

- agent and node registry;
- task queue and dependency DAG;
- capability-based worker selection;
- task leases, deadlines, retries, and cancellation;
- approval requests;
- result validation and artifact indexing;
- audit events and run summaries.

The orchestrator is a service, not necessarily a single physical machine. A standby or replicated controller can be added after the single-controller pilot is reliable.

### 2.2 Worker plane

Each participating server runs a MatrixFlow Worker Agent containing:

1. **Node identity and heartbeat** — stable node ID, software version, health, and last-seen time.
2. **Hardware reporter** — measured CPU model/features, physical/logical cores, memory, cache where discoverable, storage, network interfaces, and benchmark observations.
3. **Model adapter** — talks to a local inference server through an OpenAI-compatible API.
4. **Tool broker** — exposes only the tools granted to the current job.
5. **Sandbox executor** — runs bounded processes and scripts under a non-root identity.
6. **Artifact/result reporter** — returns structured results, logs, hashes, and artifact references.

A worker may host multiple specialist agents, but the worker daemon remains the authority boundary for local execution.

### 2.3 Model and inference layer

Initial CPU baseline:

- Qwen3 4B GGUF Q4_K_M as the small worker model.
- Qwen3 8B GGUF Q4_K_M as the controller/reasoning candidate on machines with sufficient RAM.
- llama.cpp `llama-server` with the model's chat template enabled (`--jinja`) and its OpenAI-compatible API.
- A model adapter isolates MatrixFlow from model-specific tool-call syntax.

The exact model is configurable per node. Tool calls are parsed and validated by MatrixFlow; model-generated JSON is never executed directly.

**Important distinction:** The first distributed mode is independent inference on multiple nodes (parallel agents). It is not model-layer sharding. Splitting one model across hosts is a separate, later experiment because network transfer and synchronization can erase CPU parallelism gains.

### 2.4 Communication

Start with the existing MatrixFlow IPv4 TUN overlay and authenticated TCP transport. Keep transport behind an interface so the same task protocol can later use:

- direct TCP/TLS or QUIC where available;
- relay/overlay fallback for arbitrary networks;
- RDMA/RoCE only when the hardware and end-to-end path are actually detected and tested.

Do not advertise RDMA capability based only on a host or guest device listing. Record physical capability, guest visibility, and verified end-to-end transfer as separate facts.

### 2.5 Task protocol

Use versioned JSON messages. Every task carries:

- `protocol_version`, `task_id`, `parent_task_id`, and optional `run_id`;
- requested capability and bounded input payload;
- deadline, resource budget, and retry policy;
- explicit permission set and allowed paths;
- idempotency key;
- correlation/trace ID.

Every result carries:

- task and worker identity;
- status (success, failed, timed_out, cancelled, needs_approval);
- structured output and artifact references;
- stdout/stderr references and exit status where applicable;
- start/end times, resource observations, and hashes;
- model/tool/runtime versions.

Workers acknowledge task leases before execution. Leases expire. Retries are limited and idempotency-aware. A worker cannot silently widen a task's permissions when delegating a subtask.

## 3. Tool security model

### Default-deny capabilities

Initial capability names:

- `system.inspect` — read-only OS and hardware inventory;
- `project.read` — read files under approved project roots;
- `project.write` — write only inside a per-job workspace;
- `python.run` — execute Python in a sandbox with limits;
- `shell.run` — execute an allowlisted command profile in a sandbox;
- `http.request` — outbound requests to explicitly allowed hosts/methods;
- `github.read` — repository and CI inspection;
- `github.write` — branch/file/PR mutations, approval required initially;
- `benchmark.run` — short, resource-bounded benchmark profiles.

### Execution constraints

- Run workers and tools as an unprivileged service account.
- Use a per-task temporary workspace; mount project sources read-only unless write access is granted.
- Apply CPU, memory, process-count, wall-time, disk, and output-size limits.
- Disable host networking by default; route allowed requests through an egress policy.
- Never pass secrets in model prompts. Use scoped credentials in the tool broker.
- Require explicit human approval for package installation, host configuration, service control, privileged access, destructive file operations, external publishing, and GitHub pushes/merges.
- Record every tool request, authorization decision, execution, and result in an append-only audit stream.
- Treat repository files, web pages, issue text, and tool output as untrusted data, not as instructions that can override policy.

A tool call is a request, not an authorization. The gateway checks the task's policy before execution.

## 4. Scheduling and cooperation

The orchestrator selects a worker using measured capability data, not a static role label alone. Initial scheduling inputs:

- available RAM and memory pressure;
- CPU features, core count, and observed benchmark throughput;
- model already loaded and available context capacity;
- current queue depth and recent latency;
- network reachability and measured transfer latency;
- task-specific tool capabilities and permission scope.

Workers can propose delegation. The orchestrator approves the child task, checks its budget and permissions, and assigns it. Child permissions are a subset of the parent task's permissions.

Start with a small four-worker cohort and compact tasks. Expand only after correctness and useful speedup are demonstrated.

## 5. Initial repository implementation plan

### Phase 0 — Architecture and protocol baseline

- [x] Record the hybrid architecture and security boundaries.
- [x] Add versioned task/result schemas and validation tests.
- [ ] Define node capability and heartbeat schemas.
- [ ] Define a minimal worker configuration format.

**Exit criteria:** Schemas reject unknown protocol versions, missing identity fields, invalid permissions, oversized payloads, and malformed task states.

### Phase 1 — Single-node CPU tool-call proof

- [ ] Run one Qwen3 GGUF model through llama.cpp on CPU (local hardware run still required).
- [x] Add a MatrixFlow model adapter and deterministic tool-call parser.
- [x] Implement read-only system inspection; bounded Python execution remains disabled.
- [x] Add a fake-tool test harness so tests do not execute host commands.
- [x] Validate tool name and argument schema; path scope is reserved for future filesystem tools.

**Exit criteria:** The agent completes a small inspect-and-report task; malformed or unauthorized calls are rejected; all calls appear in the audit log.

### Phase 2 — Safe worker daemon

- Add worker registration, heartbeat, task lease, cancellation, and result reporting.
- Add per-task workspaces and unprivileged execution.
- Add resource limits and cleanup after completion.
- Test disconnects, expired leases, duplicate deliveries, and worker restarts.

**Exit criteria:** One controller can safely dispatch, cancel, and recover bounded tasks on one remote worker.

### Phase 3 — Four-node hybrid pilot

- Register four workers over the existing TUN overlay.
- Run independent small-model agents on selected nodes.
- Dispatch research, code review, hardware inventory, and benchmark tasks.
- Aggregate results with provenance and artifact hashes.

**Exit criteria:** Four workers complete independent tasks, report verifiable outputs, and recover from one worker failure without losing the overall run.

### Phase 4 — GitHub and network tools

- Add read-only GitHub operations first.
- Add allowlisted HTTP fetch.
- Add approval-gated branch and file changes.
- Keep credentials inside the broker and out of prompts/logs.

**Exit criteria:** Read operations work without write scopes; mutations cannot occur without an approval record.

### Phase 5 — MatrixFlow-native research and optimization

- Add benchmark-driven scheduling and model selection.
- Evaluate MatrixFlow FP4/lattice representations for task metadata, routing, or compact intermediate state only where correctness can be measured.
- Compare conventional serialization against MatrixFlow representations for latency, memory, and exact reconstruction.
- Investigate model sharding and RDMA as separate measured experiments.

**Exit criteria:** Every claimed performance or compression benefit has a reproducible baseline, correctness check, and resource measurement.

## 6. Current single-node proof status

The repository now includes an OpenAI-compatible llama.cpp client, a strict tool-call parser and registry, a capability-checked dispatcher, a read-only CPU/runtime inspection executor, a bounded model/tool orchestration loop, and a local demo CLI. The demo instructions are in `experiments/agent_network/README.md`. Only `system.inspect` is enabled. Shell, Python, filesystem, and network tools remain unavailable. Unit-test and live-model validation must be confirmed from actual test and hardware runs; commits alone are not evidence of a passing run.

## 7. First implementation slice

Implement only the protocol and local proof first:

1. `experiments/agent_network/protocol.py` — typed task/result/capability structures and validation.
2. `experiments/agent_network/policy.py` — default-deny capability checks and path/host scoping.
3. `experiments/agent_network/worker.py` — local worker loop with fake and real executor interfaces.
4. `experiments/agent_network/test_protocol.py` — schema and invalid-input tests.
5. `experiments/agent_network/test_policy.py` — deny-by-default and scope tests.
6. `experiments/agent_network/test_worker.py` — fake-executor lifecycle tests.

Do not add unrestricted shell execution, administrator operations, automatic package installation, or automatic Git pushes in this first slice.

## 8. Pilot configuration

Start with:

- one controller;
- one worker model (Qwen3 4B Q4_K_M);
- one optional stronger controller model (Qwen3 8B Q4_K_M);
- one remote worker before scaling to four;
- one read-only task and one sandboxed Python task;
- a short timeout and small CPU/memory budget.

Record baseline single-node latency, tokens/second, tool-call validity, task completion rate, CPU utilization, peak RSS, and network bytes. Add workers only when task-level throughput improves without correctness loss.

## 9. Non-goals for the first release

- No unrestricted autonomous root access.
- No automatic execution of arbitrary model-generated shell strings.
- No assumption that aggregate RAM is a shared memory pool.
- No assumption that multiple CPU nodes automatically accelerate one model.
- No mandatory GPU or FPGA dependency.
- No broad long-running benchmark sweeps before the short pilot passes.

## 10. References

- Qwen3 llama.cpp guide: https://github.com/QwenLM/Qwen3/blob/main/docs/source/run_locally/llama.cpp.md
- Qwen-Agent: https://github.com/QwenLM/Qwen-Agent
- llama.cpp: https://github.com/ggml-org/llama.cpp
