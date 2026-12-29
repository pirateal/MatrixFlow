# Stage 2 Acceptance — Worker Presence Foundation

## Implementation snapshot

Stage 2 worker-presence implementation is on branch `matrixflow-service-desktop-v1`.

The controller now supports:
- Per-worker random bearer credentials, stored as SHA-256 hashes and rotated on re-enrollment.
- Authenticated heartbeat ingestion and live capability/telemetry updates.
- ENROLLED, ONLINE and STALE worker states.
- Operator-only worker inventory and aggregate CPU/RAM metrics.
- A Linux x86-64/ARM64 worker daemon with cache inventory and secure credential-file handling.
- A hardened systemd service unit and Ubuntu installation helper for persistent workers.
- A TLS-protected MatrixFlow Mux bridge using the existing shared `tcp_mux.py` transport, with per-worker challenge authentication, reconnect recovery and a loopback-only controller API proxy.
- Native MatrixFlow FP4 logic fabric compiled as a worker shared library; workers execute deterministic LUT2 and four-bit ALU shards through the bounded job queue.
- FP4 batch fan-out API and Compute Laboratory controls split one logical workload into 1–64 independently leased shards, with per-shard worker assignment and batch progress aggregation.
- Service Manager reports native FP4 fabric availability alongside worker-local Ollama discovery.
- A durable PostgreSQL job queue with worker claims, expiring leases, bounded retries and stored results.
- Five allowlisted worker task types: SHA-256, CPU prime sieve, FP4 truth-table generation, native FP4 shard execution and system inventory.
- A browser Compute Laboratory view for submitting jobs and monitoring queue results.
- Worker-local Ollama health/model discovery and a browser Service Manager view.
- Controller-side persistent shared-storage mount and existing-domain Cloudflare Tunnel configuration templates.
- Worker-local Ollama health/model discovery with an operator Service Manager view.

The worker daemon exposes telemetry and a bounded allowlist of typed jobs. It has no remote shell, arbitrary command execution, unrestricted job endpoint or service-control API.

## CI evidence

### Stage 2 worker fabric and distributed jobs

- Run [#52588738117](https://github.com/pirateal/MatrixFlow/actions/runs/52588738117)
- Commit `7c92404e957b5c0c80d8bdd201db34a3d0463fff`
- Result: **success**
- Controller and worker daemon compile.
- API, worker daemon and queue tests: **9 passed**.
- PostgreSQL 16 applied migrations `0001_initial`, `0002_worker_heartbeat` and `0003_desktop_jobs`.
- Schema verification confirmed worker identity/telemetry and durable job lease/result columns.
- Tests exercised per-worker credential rotation, authenticated heartbeat, job claim, lease rejection, successful completion, retry and task execution bounds.

The browser Compute Laboratory frontend build also passed in [Stage 1 regression run #52588690278](https://github.com/pirateal/MatrixFlow/actions/runs/52588690278).

### Earlier worker fabric qualification

- Run [#52587757228](https://github.com/pirateal/MatrixFlow/actions/runs/52587757228)
- Commit `d4d95945f569359fed9775197f1eba2bb5e37a49`
- Result: **success**
- Python controller and worker daemon compile.
- API suite: **6 passed**.
- PostgreSQL 16 migration successfully applied through `0002_worker_heartbeat`.
- Schema verification found worker credential hash, telemetry, daemon version, identity and heartbeat columns.

The worker installer and systemd packaging passed CI in [run #52589186202](https://github.com/pirateal/MatrixFlow/actions/runs/52589186202), including Python compilation and shell syntax validation. The daemon now runs heartbeat and job polling independently; the final worker daemon qualification passed in [run #52590629013](https://github.com/pirateal/MatrixFlow/actions/runs/52590629013) with **10 tests passed** and all three PostgreSQL migrations/schema checks green.

The Ollama discovery and Service Manager API/UI passed the regression suite in [Stage 2 run #52589615594](https://github.com/pirateal/MatrixFlow/actions/runs/52589615594): **10 tests passed**, PostgreSQL migrations/schema passed, and worker-local model inventory was tested.

The Mux transport, native FP4 batch execution and service discovery passed in [Stage 2 run #52595148106](https://github.com/pirateal/MatrixFlow/actions/runs/52595148106): **14 tests passed**, including four simultaneous authenticated worker Mux sessions, concurrent API proxy traffic, forced single-worker disconnect/reconnect while peer sessions remain live, per-worker authentication, native C FP4 ALU/LUT2 shard execution, four-worker FP4 batch fan-out, batch progress aggregation, and native FP4 service inventory, plus PostgreSQL migrations/schema checks. The full frontend build, Compose/browser/API smoke and controller tests passed on the same source snapshot in [Stage 1 run #52595148079](https://github.com/pirateal/MatrixFlow/actions/runs/52595148079). The matching frontend build and full Compose browser/API smoke passed in [Stage 1 run #52589615511](https://github.com/pirateal/MatrixFlow/actions/runs/52589615511).

The final storage-mount and Cloudflare-template snapshot passed both workflows: [Stage 2 run #52589766527](https://github.com/pirateal/MatrixFlow/actions/runs/52589766527) and [Stage 1 run #52589766564](https://github.com/pirateal/MatrixFlow/actions/runs/52589766564). The latter requalified the Compose stack with the controller data-directory mount. The Cloudflare files are configuration templates only; no domain route or Access policy was activated. Persistent controller systemd startup, PostgreSQL backup service/timer and install scripts were added; deployment asset validation passed in [run #52590395503](https://github.com/pirateal/MatrixFlow/actions/runs/52590395503).

A later run on the documentation-updated snapshot also passed:

- Run [#52587812997](https://github.com/pirateal/MatrixFlow/actions/runs/52587812997)
- Commit `97c5ca2831f6ca6dd29a9f7fa7ed2ceded7cf3bc`
- Result: **success**.

### Stage 1 regression qualification

On the Stage 2 frontend/controller snapshot:

- Frontend build passed in [run #52587830521](https://github.com/pirateal/MatrixFlow/actions/runs/52587830521).
- Controller compile, tests and PostgreSQL migration passed in the same run.
- Full Compose browser/API smoke passed: PostgreSQL, FastAPI and Nginx/React started; browser gateway, login, worker enrollment, inventory and CSRF logout were verified.

## What is proven

The controller can persist worker identities, issue per-worker credentials, accept authenticated heartbeats, expose fresh telemetry, aggregate live CPU/RAM inventory, discover worker-local Ollama/model inventory, and persist/lease/retry/complete allowlisted distributed jobs. The daemon compiles, its built-in tasks and Ollama probe are covered by deterministic tests, and a hardened systemd installation path is provided. Workers compile the native FP4 logic fabric and can execute bounded LUT2/ALU4 shards; the controller can fan out a batch across independent queue claims and report per-shard completion. The authenticated Mux bridge and worker client pass local TLS/Mux/API proxy and reconnect integration tests. The frontend builds and provides live worker metrics, a job submission/queue view and service discovery.

## What is not yet proven

- No real three-machine or four-machine daemon deployment has been qualified by these CI runs; job queue correctness is currently API/worker-function qualified, not yet a live cross-host execution result.
- The controller and worker systemd units have not yet been installed and exercised on a persistent user-owned host; the installer scripts are syntax-qualified only.
- Mux traffic has only been qualified locally in CI. Real independent-host connectivity, firewall restrictions and sustained multi-host load remain unqualified. The reconnect test is a local transport fault-injection test, not a WAN failover qualification. Do not enable the Mux listener on a public interface.
- The Cloudflare Tunnel templates are not activated; the existing domain, tunnel credentials and Access policy must be configured on the controller host.
- The temporary HTTPS heartbeat path is not yet integrated with MatrixFlow Mux/TUN.
- The daemon must use a private HTTPS controller origin for this qualification; do not publish enrollment or heartbeat endpoints through the Cloudflare-protected browser hostname.
- Cloudflare Access, existing-domain routing and public deployment are not configured.
- Service start/stop, remote desktop, distributed jobs, model gateway and agent swarm are not implemented by this stage.
- Hybrid primary/standby replication, fencing and automatic promotion are not implemented.

## Next stage

1. Integrate worker control and heartbeat messages with the existing authenticated MatrixFlow Mux/TUN fabric.
2. Qualify at least three independent workers with distinct hardware inventories and reconnect behaviour.
3. Add a service registry and allowlisted health operations.
4. Add durable distributed job records, leases, retries, worker selection and verified result submission.
5. Only then add controlled service lifecycle operations and AI/agent orchestration.
