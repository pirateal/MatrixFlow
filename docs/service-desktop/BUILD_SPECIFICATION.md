# MatrixFlow Service Desktop — Build Specification

**Status:** approved product and deployment specification; Stage 1 qualified; Stage 2 worker presence, durable jobs, native FP4 batch compute, local service discovery and four-session Mux API integration qualified in CI; real multi-host qualification remains in progress.  
**Branch:** `matrixflow-service-desktop-v1`  
**Main branch:** no changes; no merge is authorised.

## 1. Product objective

MatrixFlow Service Desktop is a browser-based operating environment for managing a pool of independently operating Ubuntu machines as one coordinated service fabric. It is not merely a telemetry dashboard. It will provide a desktop shell, service controls, AI model and agent management, development workspaces, distributed compute, automation, files, research, remote desktop and monitoring.

The browser desktop is the operator interface. The control plane owns durable state and policy. Workers execute authorised services and jobs. MatrixFlow's authenticated internal networking carries worker communications.

## 2. Confirmed decisions

| Decision | Approved value |
|---|---|
| Desktop | Full browser-based service desktop |
| AI | Hybrid: local inference and distributed agents/models |
| Public browser access | Existing user-owned Cloudflare-managed domain |
| Edge identity | Cloudflare Access, restricted to the operator |
| Controller topology | Hybrid primary + warm standby |
| Persistent data | Controller-based storage |
| Initial worker platforms | Ubuntu x86-64 and Ubuntu ARM64 |
| CI runners | Qualification and temporary compute only; not assumed persistent |
| Branch policy | Work on this feature branch; never merge to `main` without explicit approval |

## 3. Deployment topology

### Primary controller

The primary controller runs on persistent infrastructure controlled by the operator. It hosts:
- Browser UI and versioned operator API.
- PostgreSQL database and schema migrations.
- Authentication, roles, sessions and audit events.
- Machine and service registry.
- Scheduler and job state.
- Agent/BBS integration and model gateway.
- Shared-file metadata and initial shared-file storage.
- Notifications and monitoring history.

### Warm standby controller

A separately provisioned controller is maintained as a warm standby. It is not an independently writable second primary. The first release records readiness and replication/failover state but does not claim automatic safe promotion until database replication, fencing, lease ownership and recovery tests are implemented.

Required later safeguards:
- Single-writer ownership and fencing.
- Replicated PostgreSQL with tested recovery point and recovery time objectives.
- Durable controller lease and generation number.
- Promotion only after primary loss is confirmed and old-primary writes are fenced.
- Failback procedure and operator-visible audit trail.

### Workers

Workers run a MatrixFlow daemon and advertise identity, architecture, CPU, memory, cache, GPU, service inventory and health. They establish outbound authenticated connections to the controller. Worker-local storage is a working cache unless explicitly promoted to durable shared storage.

### Cloudflare

Use the existing Cloudflare-managed domain. Configure a named, remotely managed Cloudflare Tunnel to the browser gateway and protect the hostname with Cloudflare Access. Keep browser ingress separate from worker ingress. Retain MatrixFlow inner TLS, worker identity and application authorization. Do not expose raw Ollama, SSH, VNC, TUN routes, arbitrary TCP proxying or worker administration ports.

Cloudflare credentials and tunnel tokens are deployment secrets and must never be committed or emitted in logs. The hostname is not considered deployed until external DNS, Access policy, HTTPS content and authenticated application checks pass.

## 4. Application catalogue

1. Home / Control Centre
2. Machines and hardware inventory
3. AI Laboratory and model gateway
4. Agent Swarm and Matrix BBS
5. Network Manager
6. Remote Linux Desktop
7. Development Studio
8. MatrixFlow Compute Laboratory
9. Workflow Automation
10. Shared Files
11. Search and Research
12. Database Explorer
13. Monitoring and Alerts
14. Service Manager
15. Settings and Access Control

Applications are independently registered modules in the desktop shell. A module may be shown as planned until its real backend is implemented. No fabricated live telemetry or simulated successful operations may be presented as production state.

## 5. Technology baseline

- Frontend: React + TypeScript + Vite.
- Backend: Python FastAPI.
- Database: PostgreSQL.
- Migrations: Alembic.
- Worker daemon: Python initially; reuse native C networking/runtime components where appropriate.
- Internal networking: existing MatrixFlow authenticated Mux/TUN and service allowlists.
- Model runtime: Ollama plus an authenticated OpenAI-compatible model gateway.
- Agent messaging: existing Matrix BBS and task APIs.
- Remote desktop: XFCE + noVNC, separately authenticated and protected.
- Browser ingress: named Cloudflare Tunnel + Cloudflare Access.
- Deployment: Docker Compose for controller services; native/systemd worker services where appropriate.

Do not rewrite the proven network fabric or duplicate the BBS. Integrate existing implementations behind typed service interfaces.

## 6. Core application requirements

### Desktop shell
- Login, application launcher, navigation, workspace state, notifications and responsive layouts.
- Window management and multiple workspaces in later UI iterations.
- Persistent user preferences and restoreable workspace layout.
- Browser and mobile-compatible monitoring.

### Machine and service control
- Machine identity independent of IP address.
- Worker enrollment, heartbeat, last-seen and stale/offline transitions.
- Hardware capability inventory and service health.
- Safe typed actions with authorization, deadlines, idempotency and audit records.
- No arbitrary shell or unrestricted host/port proxy in the public API.

### Hybrid AI and agents
- Local and remote Ollama endpoints behind one authenticated model gateway.
- Agent identities, roles, workspaces, conversation histories and permissions.
- BBS messages, task creation/claim/execute/result/review.
- Tool broker validates tool names and JSON schemas; model output is never executed directly.
- Independent model replicas must not be mislabeled as layer-sharded inference or true MoE.

### Files and development
- Controller-backed shared storage initially; worker scratch areas remain temporary.
- Hash-verified transfers, explicit permissions, quotas and audit.
- Isolated agent workspaces, code editor, terminals and GitHub integration.
- No automatic merge to `main`.

### Compute and automation
- Scheduler uses advertised CPU, RAM, architecture, cache and accelerator capabilities.
- Job records include source commit, configuration, hardware, timings, correctness checks and output hashes.
- Durable workflow state, retries, deadlines, cancellation and human approval gates.

### Research, database and monitoring
- Search adapters preserve source URLs and citations.
- Database Explorer is read-only by default; migrations and destructive operations require elevated approval.
- Telemetry labels live, cached, stale, unavailable and illustrative values distinctly.
- Audit logs redact secrets, tokens, private addresses and sensitive process details.

## 7. Security invariants

1. Browser operator identity is separate from worker identity and agent identity.
2. Cloudflare Access is an outer edge gate, not a replacement for application authorization.
3. Worker links retain MatrixFlow authentication and TLS protections.
4. Workers connect outbound; no worker administration port is publicly exposed.
5. Raw model endpoints remain loopback/private and are reached through an authenticated gateway.
6. Tool execution occurs in a permissioned broker, never directly from model output.
7. Privileged operations require role/capability checks and, where specified, operator approval.
8. Every accepted, rejected, dispatched, completed, failed and cancelled action is auditable.
9. Secrets are injected at deployment time and never stored in Git.
10. Controller failover must fence the old primary before enabling writes on standby.

## 8. Delivery stages

| Stage | Scope | Completion gate |
|---|---|---|
| 1 | Desktop foundation, API, login, DB migrations, worker registration | Login works; migrations apply; worker enrollment and listing pass tests |
| 2 | Worker daemon, MatrixFlow network integration, inventory and service manager | Multiple real workers register, report and reconnect |
| 3 | Hybrid AI, model gateway, BBS swarm and permissioned tool broker | Local and remote agents exchange real messages and execute approved tasks |
| 4 | Development Studio and file manager | Isolated workspaces and hash-verified cross-worker file transfer |
| 5 | Compute Lab and automation | Distributed job and durable workflow reports verify |
| 6 | Remote desktop and research | Protected interactive desktop and cited research workflow |
| 7 | Cloudflare production edge, standby failover, backup/restore and hardening | External access and failover pass independent qualification |

## 9. Current implementation status

The executable implementation lives in `experiments/service_desktop/` on `matrixflow-service-desktop-v1`.

- Stage 1: React desktop shell, FastAPI controller, operator login/session/CSRF, PostgreSQL migrations and full Compose browser/API smoke — qualified.
- Stage 2 foundation: per-worker credentials, authenticated heartbeats, live CPU/RAM/cache inventory, Ollama loopback discovery, persistent leased job queue, bounded retries, built-in SHA-256/prime/FP4-truth-table/inventory tasks, native C FP4 LUT2/ALU4 shard execution, 1–64 shard FP4 batch fan-out and progress aggregation, Compute Laboratory FP4 batch fan-out, Service Manager discovery of Ollama and native FP4 readiness, Ubuntu systemd worker packaging, and local four-worker TLS/Mux/API proxy with reconnect recovery — qualified in CI (14 tests).
- Stage 2 network completion: the optional authenticated Mux API bridge now carries worker API traffic over the existing MuxTunnel stream implementation and locally recovers after a forced disconnect; real private-interface multi-host operation, three or more physical hosts, WAN reconnect/failover and sustained load remain unqualified.
- Cloudflare: named tunnel and Access configuration templates prepared for the existing domain; not activated.
- Controller HA: hybrid primary/warm standby documented; replication, fencing and promotion not implemented.

Qualification records: [Stage 1 acceptance](STAGE1_ACCEPTANCE.md), [Stage 2 acceptance](STAGE2_ACCEPTANCE.md), [Stage 2 worker and job protocol](STAGE2_WORKER_FABRIC.md), and [Cloudflare deployment guide](../../deployments/cloudflare/README.md).

## 10. Stage 1 boundaries

Stage 1 does not claim:
- Production Cloudflare deployment or a public URL.
- Live multi-worker connectivity.
- Automatic controller failover or PostgreSQL replication.
- Real service start/stop on workers.
- Live AI inference, agent tool execution, distributed compute or remote desktop.

It must deliver a working local desktop shell and controller foundation with tests and durable documentation. Later stages add operational capability without replacing the core APIs.
