# MatrixFlow Runner Progress Monitor and Watchdog

**Branch:** `matrixflow-ai-compute-worker-v1`  
**Status:** M1 live Actions monitor and first M2 independent-heartbeat increment implemented and CI-tested  
**Main:** unchanged

## Decision

Add a dedicated MatrixFlow monitor/coordinator role to every multi-runner experiment. It must observe both:

1. **GitHub Actions lifecycle:** job queued/in progress/completed, current step, step start/end, conclusion, cancellation and run-level state.
2. **MatrixFlow worker lifecycle:** authenticated registration, independent heartbeat, current phase, progress counters, resource pressure, task lease, last useful progress, and structured failure reason.

Neither view is sufficient alone. GitHub step status cannot tell whether a worker is making useful progress inside a long step; a worker heartbeat alone cannot tell whether the runner is stuck before it joins the MatrixFlow fabric.

The monitor is a control-plane service. It must not proxy inference tensors or become a compute bottleneck. Bulk data remains on the existing authenticated MatrixFlow transport.

## Findings in the current implementation

- The hardware pool already has a controller role in `pool_fabric.py`, a SQLite-backed registry and task leases in `pool_manager.py`, authenticated MuxTunnel control streams, worker heartbeats, and a separately qualified controller-takeover path.
- The existing pool worker sends heartbeats from its main claim/execute loop. A long synchronous task can therefore delay the next heartbeat. Heartbeat transmission must move to an independent thread or task so it continues while inference, compilation, or another bounded task is running.
- The pool registry records worker last-seen time and task events, but does not yet store a worker's named preparation phase or percentage/counter progress.
- The eight-worker AI workflow starts a separate controller job, but worker setup (Ollama installation, model pull, native build and local inference smoke test) occurs before the worker joins the authenticated pool. The controller cannot see detailed MatrixFlow progress during that preparation.
- The older four-runner llama.cpp workflow has worker-01 double as controller and compute worker. It has no separate live watchdog, uses long job-level timeouts, and uploads the detailed runner report at job end. Its model download and compilation phases are not visible in the MatrixFlow pool registry.
- The controller-takeover experiment proves a separate controller runner can restore a checkpointed SQLite database and accept worker reconnections. The checkpoint is transferred as a short-lived Actions artifact; this is not a permanent state store.

## Proposed topology

```text
                    GitHub Actions API
                           |
                 job/step/run observer
                           |
                  MatrixFlow Monitor
                 (dedicated controller)
                    /          \
       authenticated control    watchdog/actions
              /                   \
      MatrixFlow MuxTunnel         GitHub API
          /   |   \
       x86   x86  ARM ... workers
       |      |    |
   phase + heartbeat + task lease + resource telemetry
          \   |   /
          SQLite event/state journal
```

For hosted experiments, one dedicated Ubuntu x86-64 job can run the monitor for the lifetime of the workflow. It starts before the worker cohort and remains separate from compute jobs. For an always-on pool, the monitor should move to a persistent Ubuntu server/workstation; GitHub-hosted runners are ephemeral and cannot provide a permanent monitoring service. Keep a second controller eligible for takeover using the already-qualified generation/reconnect mechanism.

Do not introduce another network overlay, Tailscale, public worker listener, or direct public RPC endpoint. The monitor uses the existing authenticated MatrixFlow reverse-link/MuxTunnel control plane. GitHub Actions API observation is a separate read/control channel with the minimum required token permissions.

## Worker reporting contract

Each worker reports these structured fields:

- Stable worker ID, run ID, job ID, architecture and controller generation.
- State: `starting`, `preparing`, `connecting`, `ready`, `running`, `recovering`, `failed`, or `stopping`.
- Phase name such as `install_runtime`, `download_model`, `compile_backend`, `local_smoke_test`, `connect_fabric`, `load_model`, or `generate`.
- Phase start time, last progress time, completed/total units when measurable, and a short human-readable message.
- Last heartbeat, task ID/lease attempt, CPU utilisation, available RAM, disk free space, process RSS, and optional network counters.
- Structured error class, failing phase, bounded diagnostic tail, and retryability classification.

Do not send prompts, model output, tokens, credentials, environment dumps, or arbitrary log contents as telemetry. Keep diagnostics bounded and redact secrets.

Long-running operations must report progress from their own subprocess output or byte/token counters. A phase heartbeat means the worker is alive; a progress update means the operation is advancing. Track these separately.

## Watchdog behaviour

Use configurable thresholds per phase rather than one large workflow timeout:

| Condition | Initial policy |
|---|---|
| No worker heartbeat | Warn after 6 seconds; mark suspect after 12 seconds |
| Heartbeat lost | Recover task lease and begin standby promotion after the existing pool timeout |
| No phase progress | Warn after 90 seconds; inspect process/resource state before declaring stalled |
| Model download | Report bytes downloaded / total; retry transient network failures with bounded exponential backoff |
| Build | Report current build target/output; enforce a phase-specific maximum |
| Memory pressure / disk exhaustion | Stop before OOM or filesystem failure; report the measured limit |
| Repeated same failure | Stop retrying that worker/phase and preserve its diagnostic report |
| Controller lost | Promote/restart a higher-generation controller and reconnect workers using the existing takeover protocol |

These are starting defaults, not hard-coded truths. Calibrate them from measured phase durations and runner type. A worker that is busy but making progress must not be killed just because it has not completed a whole phase.

Every watchdog decision must be auditable: observed evidence, threshold, action, and outcome.

## Failure and retry policy

1. Detect a failed job or stalled phase early.
2. Preserve the worker's bounded diagnostic report and last telemetry before replacement.
3. Retry only the failed worker/job where possible; do not restart successful workers unnecessarily.
4. Use bounded retries with jitter and a new worker/job identity for a replacement.
5. Reuse task leases and idempotency keys so a lost worker cannot commit a stale result.
6. For a whole-run cancellation, record the monitor's reason and the failed worker/step IDs first.
7. Never wait for a two-hour job timeout when a short, evidence-based watchdog can establish that a worker is stuck.

GitHub Actions exposes job/step state through its API and supports workflow-run cancellation. Its cancellation API is run-scoped rather than a general-purpose per-job kill switch. For an individual worker, prefer a MatrixFlow stop/cancel command over its authenticated control stream; if that worker is stuck before connecting, use a dedicated job boundary and let the workflow supervisor cancel/retry the run or job through the supported Actions controls.

## Workflow shape

1. Start preflight and monitor early.
2. Start worker jobs in parallel with `fail-fast: false`.
3. Each worker immediately registers its job identity and initial state, before expensive setup.
4. Worker performs each preparation stage with a finite step timeout and emits phase/progress updates.
5. Worker joins the existing authenticated MatrixFlow fabric as soon as its control runtime is available; subsequent work is driven by task leases.
6. Monitor polls GitHub run/job/step state and consumes MatrixFlow heartbeats/progress concurrently.
7. If a phase stalls or fails, monitor records evidence, requests a worker stop when connected, and initiates a bounded retry/replacement.
8. At completion, publish a concise live summary and upload a full machine-readable report even on failure/cancellation.

Keep the existing 4-active/4-standby qualification policy separate from inference experiments that intentionally use more active workers.

## Live operator view

The monitor should publish one compact status snapshot every 5 seconds:

- Cohort: expected / queued / starting / online / ready / failed.
- Per worker: architecture, current step, current phase, progress, heartbeat age, CPU/RAM/disk, task and retry count.
- Overall phase and elapsed time.
- Warnings, failure diagnosis and next watchdog action.
- Links to the exact GitHub job logs and artifact report.

Expose the same snapshot as JSON for agent clients and a simple terminal dashboard first. A web UI can be added later; it must use the same underlying monitor API.

## First implementation increment

The first GitHub Actions observer is now implemented:

- `experiments/hardware_pool/run_monitor.py` polls the current workflow's Actions jobs API every five seconds.
- It renders controller/worker job state, active or last step, conclusion and elapsed time, and writes the current snapshot to the GitHub step summary.
- It detects failed controller/worker jobs immediately. With `--cancel-on-failure`, it requests cancellation of the workflow run through the GitHub Actions API instead of allowing other workers to sit in reconnect loops until their individual timeouts.
- `experiments/hardware_pool/test_run_monitor.py` covers live-step rendering, failure identification, cohort completion and fast-cancel behaviour.
- The AI compute pool workflow now has a separate monitor job with `actions:write`; worker/controller jobs remain separate. The monitor does not proxy compute data.

This is intentionally read/control-plane-only. It does not yet observe detailed phase progress inside a worker or cancel a single matrix job independently. The next increment adds worker phase telemetry over the existing MuxTunnel.

## Independent worker heartbeat increment

A second control stream kind, `pool-heartbeat`, is now opened over the same authenticated MuxTunnel session. It is not a new connection fabric or public listener.

- The original `pool-control` stream remains responsible for registration, task claims, task completion and task failure.
- The separate `pool-heartbeat` stream has its own RPC reader/writer and updates the same SQLite worker registry.
- A dedicated worker thread sends heartbeats while the main worker thread is executing a synchronous task.
- The heartbeat thread also refreshes the worker's active/standby role, so a standby promoted during a long task can become eligible for work after the current task returns.
- Heartbeat failure is propagated to the worker loop; task results are not committed after a heartbeat failure is detected.
- Tests cover independent heartbeat operation, role refresh, connection failure propagation, and controller routing of the separate authenticated heartbeat stream.

This closes the specific liveness blind spot where a worker could be alive and computing but appear offline because its main thread was busy. It does not yet provide percentage/progress inside model downloads or inference. That remains the next telemetry increment.

### M1 — Fast visibility and fail-fast
- Add a monitor job to the distributed inference workflow.
- Poll GitHub job/step status and emit a live cohort table.
- Split model download, build, connection and inference into separately timed steps.
- Add explicit timeouts/retries to network and model-download commands.
- Ensure all failure paths upload diagnostic artifacts.

### M2 — Worker telemetry over the existing fabric
- Add independent heartbeat transmission during task execution.
- Add validated `progress` and `worker_state` RPC messages to the existing pool control stream.
- Persist phase/progress snapshots and watchdog events in SQLite.
- Add tests for heartbeat during a long task, stale progress, reconnect and duplicate/out-of-order updates.

### M3 — Watchdog and recovery
- Add phase-specific stall detection and safe worker stop.
- Retry only failed work with bounded backoff and lease/idempotency protection.
- Add monitor/controller takeover and generation fencing to prevent two active controllers.

### M4 — Persistent monitor host
- Deploy the monitor on a persistent Ubuntu x86-64 server/workstation.
- Keep workers on Ubuntu x86-64 and Ubuntu ARM64.
- Use existing authenticated MatrixFlow connections; do not require inbound worker ports.
- Retain the controller journal on durable storage and qualify restart/recovery.

## Acceptance tests

- A deliberately delayed worker continues to heartbeat while its task runs.
- A deliberately stalled worker is identified within the configured watchdog window, not at the job's maximum timeout.
- A worker that reports progress is not falsely classified as stalled.
- A failed worker is replaced and its leased task is safely recovered exactly once.
- A setup failure before fabric connection is detected from GitHub job/step telemetry.
- Controller loss causes a higher-generation controller to take over without accepting stale writes.
- The live status snapshot matches the final job conclusions and uploaded artifacts.


## Incident analysis — cancelled distributed llama.cpp run 52938844755

The cancelled run's logs are still available and identify a deterministic workflow/CLI mismatch:

- All four Ubuntu 24.04 runners completed dependency installation, hardware inventory and the llama.cpp RPC build successfully.
- Workers 02, 03 and 04 each started their local RPC listener successfully and entered the MatrixFlow worker-generation connection loop.
- Worker 01 then attempted to start the controller, but the current `tun_mux_overlay.py controller` CLI requires both `--tls-cert` and `--tls-key`. The workflow invocation supplied neither.
- The controller exited immediately with: `tun_mux_overlay.py controller: error: the following arguments are required: --tls-cert, --tls-key`.
- Because worker 01 was also the controller host in this older workflow, no controller became available. The other three runners remained in their reconnect loop until the whole run was cancelled. No 32B model download or inference benchmark began.

This was not evidence that the four runners lacked enough RAM or that llama.cpp RPC itself failed. The RPC build succeeded on all four; three remote RPC listeners started. The experiment failed at controller startup due to stale workflow arguments.

The monitoring gap made the failure expensive: there was no independent observer that surfaced the controller's fatal CLI error immediately and marked the other three workers as blocked on a missing controller. A monitor should have reported the controller failure within seconds and stopped/replaced the cohort instead of leaving workers waiting.

**Corrective decision:** do not simply rerun this old TUN-overlay workflow as the next inference test. The resource-scaling plan already calls for using the newer authenticated hardware-pool MuxTunnel rather than reviving a parallel overlay. Build the first monitored inference test on that fabric, with a dedicated controller/monitor job separate from compute workers. If the legacy workflow is retained for regression testing, generate an ephemeral TLS certificate/key before controller launch and pass both required arguments, then add a fast controller-startup health gate.


## Live validation results

### Read-only progress smoke test

- Workflow run: [52943558719](https://github.com/pirateal/MatrixFlow/actions/runs/52943558719)
- Two independent Ubuntu 24.04 worker jobs were observed by the separate monitor job.
- The monitor printed refreshed snapshots every two seconds, including each worker's current step and elapsed time.
- It observed both workers transition from startup to ready and then completion.
- Final result: all expected jobs completed successfully; monitor job passed.

### Failure detection and early cancellation test

- Workflow run: [52944001939](https://github.com/pirateal/MatrixFlow/actions/runs/52944001939)
- One worker deliberately failed after startup; the second worker was deliberately held in a 120-second sleep.
- The monitor detected the failed worker, printed the cohort state, and requested workflow cancellation through the GitHub Actions API.
- The slow worker ended as `cancelled`; it did not wait for its 120-second sleep or the four-minute job timeout.
- The overall workflow correctly ended as `cancelled`, which is the expected outcome of the deliberate failure-injection test. The monitor's cancellation request is visible in its logs.

### Pool heartbeat validation

- Workflow run: [52943905993](https://github.com/pirateal/MatrixFlow/actions/runs/52943905993)
- Python compilation, C FP4 kernel build, scheduler tests, transport tests and hardware-pool unit tests all passed.
- The test suite now covers independent heartbeat transmission while the worker's main thread is busy, role refresh, heartbeat failure propagation, and routing the additional authenticated heartbeat stream through the existing controller.
- Result: workflow passed.

These tests establish the first two monitoring layers: GitHub job/step visibility with fast cohort abort, and worker liveness independent of synchronous task execution. They do not yet prove an eight-worker AI pool with the new second heartbeat stream under real long-running inference. That remains a required integration qualification before relying on the change for production pool runs.
