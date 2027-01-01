# Swarm Deck V3 — Feature Map and Engineering Design

## Purpose

Swarm Deck V3 turns the original mobile status console into the public MatrixFlow Technology Hub: a research centre, interactive computing laboratory, distributed-systems observatory, AI endpoint client and contribution gateway.

V3 is an additive evolution of Swarm Deck. It preserves the public read-only telemetry API and authenticated worker fabric while adding separate operator-only task routes. It does not replace the controller, task queue, worker transport or pool manager.

## Branch and release policy

- Development branch: `matrixflow-swarm-deck-v3`.
- Base: `matrixflow-swarm-deck-community-v2`.
- The `main` branch remains untouched.
- No merge is authorised by this work.
- The V3 public preview is launched only by its branch-specific GitHub Actions workflow.
- The V2 branch remains the rollback/reference point.

## Site map

| Area | Main purpose | Data source |
|---|---|---|
| Home | Project overview and live highlights | Sanitized controller snapshot + static content |
| Network Observatory | Worker topology, hardware and events | GET /api/v1/status |
| Research Centre | FP4, Boolean logic, matrices, cache, CCA, distributed execution and AI | Curated documentation |
| Architecture Explorer | Logical execution layers and security boundaries | Curated architecture explanation |
| Circuit Laboratory | Boolean descriptors, full adder, FP4 tile editor and vector arithmetic | Local browser calculations |
| Cache Laboratory | Naive vs blocked matrix multiplication | Local browser JavaScript microbenchmark |
| Distributed Simulator | Queue, worker failure, requeue and standby promotion | Local simulation state only |
| AI Laboratory | OpenAI-compatible model discovery and chat | Direct browser-to-provider request |
| Code Lab | Snapshot command interpreter and isolated JS scratchpad | Sanitized snapshot + sandboxed browser iframe |
| Task Control | Authenticated bounded task submission and live result inspection | Bearer-authenticated controller API + SQLite queue |
| Ubuntu Workspace | Temporary XFCE desktop and terminal on controller runner | Protected noVNC HTTPS tunnel |
| Academy | Learning paths, glossary and FAQs | Curated documentation |
| Roadmap | Existing foundations and proposed work | Curated project plan |
| Community | Contribution links and guidelines | GitHub links and curated content |

## API contract

The V3 console keeps public telemetry separate from operator actions.

Public read-only endpoints:
- GET /api/v1/status: sanitized controller snapshot, task counts and the non-secret workspace URL when available.
- GET /api/v1/health: public service health and readiness.
- GET /api/v1/openapi.json: operator API schema (no credentials or task data).

Operator endpoints (all require `Authorization: Bearer SWARM_OPERATOR_TOKEN`):
- POST /api/v1/tasks: submit a bounded task.
- GET /api/v1/tasks?limit=25&status=queued: list recent tasks.
- GET /api/v1/tasks/{task_id}: inspect one task and result.

The controller accepts only `fp4.vector_add` (equal-length integer vectors, values 0–15, up to 8192 cells) and `system.inspect` (empty payload). Requests are capped at 64 KiB, API queue admission is capped at 100 queued tasks, and retry attempts are limited to 1–5. No arbitrary shell, Python, filesystem or network execution is exposed through this API. See `TASK_API.md` for the exact contract.

The browser Task Control page keeps the bearer token in page memory only. The desktop and API share one repository Actions secret; the secret is never emitted in comments, step summaries or public logs. Without the secret, the public dashboard still runs but the desktop and operator task API remain disabled.

## Boot lifecycle and process supervision

The live preview uses a staged boot rather than treating an open HTTP port as a healthy swarm.

1. **Relay ingress:** start the Cloudflare relay tunnel, extract its Quick Tunnel URL with the shared tested parser, and fail immediately with the tunnel log if the process exits or no URL appears.
2. **Local services:** start the read-only HTTP service, then bind the authenticated MatrixFlow reverse-link relay listener.
3. **Rendezvous:** publish the run-scoped worker rendezvous record only after the relay listener is bound.
4. **Worker admission:** wait for all eight expected worker IDs to authenticate and register, with four active and four standby.
5. **Data-plane smoke test:** submit four small FP4 vector-add jobs through the real queue and verify each returned SHA-256 digest.
6. **Public readiness:** only then report `ready=true`; the dashboard URL is not published before the public homepage and full readiness check pass.
7. **Runtime watch:** the workflow checks controller and Cloudflare child processes and the local health endpoint every ten seconds. Worker loss after boot is reported as degraded telemetry. A failed controller or tunnel process fails the run with retained diagnostics rather than silently leaving a broken public page.

The health endpoint separates process liveness from useful service readiness:

- `ok`: the service has not entered its explicit failed state.
- `control_plane_ready`: the relay listener is bound and worker rendezvous is published.
- `ready`: the full worker roster is registered and startup FP4 jobs passed digest checks.
- `degraded`: the booted pool has since lost a worker or active capacity.
- `checks`: individual HTTP, relay, rendezvous, worker-fabric and startup-task gates.

Controller and tunnel logs, local/public health snapshots, and per-worker logs are retained as workflow artifacts. Supervisor heartbeat lines include the current phase, worker counts, pool capacity and child PIDs.

### Failure evidence and current qualification state

The cancelled preview run `53083814547` showed that Cloudflare had successfully created a relay Quick Tunnel, but the workflow's double-escaped shell regular expression failed to extract the URL. The controller stopped before publishing rendezvous; workers consequently waited for a record that did not exist. This was a bootstrap parsing error, not a demonstrated TLS/MuxTunnel failure.

The first preflight of the revised boot code (`53084636236`) then caught an outdated test assumption: the health endpoint now returns structured worker/readiness fields. The test was updated to distinguish the status snapshot's worker list from the health endpoint's worker summary. The latest commits still require a fresh Actions run before the boot changes can be treated as CI-verified.

The Quick Tunnel URL remains temporary. Stable-address failover requires a Cloudflare Named Tunnel and a separately qualified controller ownership/lease procedure. Process monitoring on one controller runner does not, by itself, prove controller failover or uninterrupted address continuity.

## Data provenance labels

V3 separates three types of information:

1. **Live controller data:** sourced from the current public status endpoint. Includes only fields deliberately exposed by public_snapshot.
2. **Local browser demonstrations:** calculations performed in the visitor's browser. They do not execute on MatrixFlow workers.
3. **Static research and roadmap content:** explanatory material and planned work. It is not presented as live telemetry or a completed benchmark.

The topology view uses a visual arrangement of reported workers. It is not a geographic map, latency graph or proof of direct peer routing.

The Cache Lab measures JavaScript execution on the visitor's device. It is an educational microbenchmark and not a substitute for native MatrixFlow benchmarks, CPU performance counters or controlled server measurements.

The Distributed Lab is a browser-only simulation. It cannot terminate, control or dispatch tasks to real workers.

The AI Lab sends requests directly from the visitor's browser to the endpoint they configure. Credentials are kept in tab-scoped session storage and are not sent through MatrixFlow. Visitors are warned not to use shared devices.

## Security invariants

- Public status and health remain read-only; task submission and task results are operator-authenticated.
- Existing GitHub run/job identity checks and pinned inner TLS remain the worker admission and transport boundaries.
- No unauthenticated shell, SSH, private worker RPC or raw model server port is exposed by the public dashboard.
- The optional Ubuntu desktop is separately protected by HTTP Basic authentication; its VNC and WebSocket listeners bind to loopback.
- The operator task API uses constant-time bearer-token comparison, bounded JSON and an allowlist of worker capabilities; the token is never displayed in public workflow output.
- Browser scratchpad uses a disposable iframe with sandbox permissions limited to scripts; its embedded CSP denies network connections.
- The AI client is an explicitly configured direct browser connection, not a MatrixFlow proxy.
- Community chat is not enabled as a multi-user service. V3 links to GitHub for shared contributions.
- Public content must escape controller-provided strings before placing them into HTML.

## Verification checklist

### Static and syntax checks
- Python modules compile.
- Existing hardware-pool unit tests pass.
- Existing reverse-bridge resilience tests pass.
- V3 page contains required navigation sections.
- Extracted V3 JavaScript passes node --check.

### Browser-local labs
- All 16 Boolean descriptors render four input/output rows.
- Full-adder outputs match the sum and carry truth table.
- FP4 cell edit, rotate, transpose, randomize and reset work.
- FP4 vector inputs are validated to 0..15 and equal lengths.
- Cache kernels return matching results within floating-point tolerance.
- Distributed simulation labels itself as local-only and supports failure/requeue/promotion/recovery.
- JavaScript scratchpad remains isolated and stops long-running scripts.

### Public API and page behaviour
- Root page contains the V3 title and navigation.
- Public status endpoint remains read-only.
- Task POST requests require a valid bearer token and allow only the two documented capabilities.
- Unauthenticated task reads and submissions are rejected; queue and vector bounds are enforced.
- Missing telemetry results in a usable offline state.
- No sensitive inventory fields are added to public_snapshot.

### Live deployment checks
- Homepage and public health endpoint pass before publication.
- Controller confirms the expected authenticated worker roster before claiming full pool availability.
- A genuine failover test must inject a worker loss and record promotion plus task continuity before it is called successful.
- The ephemeral Quick Tunnel URL must be labelled temporary.
- A permanent public hostname requires the repository's Cloudflare Named Tunnel configuration.

## Next engineering candidates

### Live observability
- Version the public telemetry schema.
- Retain a bounded time series of status samples.
- Add worker drill-down with only whitelisted hardware fields.
- Add measured latency only after a trustworthy probe is integrated.
- Add routing path details only when sourced from actual route registrations.

### Reproducible experiment registry
- Store experiment manifests with source commit, workflow run, runner architecture, CPU inventory, data size, compiler/runtime, checksum and raw measurements.
- Render benchmark charts only from validated artifacts.
- Link each result to its source and reproduction command.

### Computing tools
- Schematic editor for composable truth-table primitives.
- Export/import of documented FP4 netlists.
- Multi-bit adder and ALU composition workbench.
- Multidimensional tensor layout explorer.
- Native benchmark runner for operator-authorized experiments.

### AI and agents
- Registry of model services that explicitly announce themselves.
- Model benchmark manifests and memory requirements.
- Planner/engineer/verifier orchestration with permission-scoped tools.
- Bounded public demo endpoint separated from private operator models.

### Community
- Start with GitHub issues, pull requests, discussions if enabled, tutorials and contribution guides.
- Do not enable shared chat until authenticated identity, abuse controls, moderation, reporting and retention are implemented.

## Explicit non-goals for public V3

- No public shell or arbitrary command execution.
- No public SSH or worker RPC.
- No public model-server port exposure.
- No claim that CPU clocks are removed.
- No claim of physical FPGA execution.
- No claim that browser microbenchmarks are native hardware performance results.
- No public shared chat backend without a security design.


## Operator additions

### Ubuntu Workspace

The controller runner can host an ephemeral Ubuntu 24.04 XFCE desktop with xfce4-terminal, Xvfb, x11vnc and noVNC/websockify. The terminal starts in the checked-out MatrixFlow repository. The VNC port and WebSocket proxy bind only to loopback; websockify protects noVNC HTTP assets and WebSocket upgrades with HTTP Basic authentication. Cloudflare provides HTTPS to the temporary browser endpoint.

The desktop is a shell on the controller runner, not an SSH or shell session on each worker. It is destroyed with the GitHub Actions run. It must not be used to store durable data or secrets. See `OPERATOR_WORKSPACE.md`.

### Operator task API

The task API adds authenticated task submission and observation to the existing HardwarePool SQLite queue. It does not create a second scheduler or transport. Worker execution continues through the established authenticated reverse-link/MuxTunnel sessions. The API has a deliberately small capability surface and rejects shell-like task names. See `TASK_API.md`.

### Required repository configuration

Because MatrixFlow is a public GitHub repository, the workflow must never print operator credentials to the run summary, logs or issue comments. Create a repository Actions secret named `SWARM_OPERATOR_TOKEN` containing a 32–128 character token generated locally (letters, digits, underscore and hyphen). The same token protects the desktop login and operator task API. Do not paste it into chat, commit it, or put it into issue comments. Without the secret, the public dashboard still runs but the desktop and operator task API remain disabled.
