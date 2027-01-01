# Swarm Deck V3 — Feature Map and Engineering Design

## Purpose

Swarm Deck V3 turns the original mobile status console into the public MatrixFlow Technology Hub: a research centre, interactive computing laboratory, distributed-systems observatory, AI endpoint client and contribution gateway.

V3 is an additive evolution of Swarm Deck. It preserves the established read-only controller API and authenticated worker fabric. It does not replace the controller, task queue, worker transport or pool manager.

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
| Academy | Learning paths, glossary and FAQs | Curated documentation |
| Roadmap | Existing foundations and proposed work | Curated project plan |
| Community | Contribution links and guidelines | GitHub links and curated content |

## API contract

The V3 console consumes the existing read-only endpoints:
- GET /api/v1/status: sanitized controller snapshot.
- GET /api/v1/health: public service health.

No new privileged endpoint is introduced. The client treats status data as optional. When the controller is unreachable, the page displays an offline state while static research and browser-local labs remain usable.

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

- The public web API remains read-only.
- Existing GitHub run/job identity checks and pinned inner TLS remain the worker admission and transport boundaries.
- No shell, SSH, private worker RPC, raw model server port or secret is exposed by the dashboard.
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
- Status endpoint remains read-only.
- API POST requests remain rejected.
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
