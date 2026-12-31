# MatrixFlow Four-Runner Agent Collaboration Experiment

**Branch:** `matrixflow-agent-collaboration-v1`  
**Workflow:** `.github/workflows/matrixflow-agent-collaboration.yml`  
**Coordinator:** `runner-agent/collaboration_server.py`  
**Trigger:** manual GitHub Actions `workflow_dispatch`

## Purpose

Qualify the end-to-end idea that four independent Ubuntu 24.04 GitHub-hosted runners can each use their own local CPU Ollama model and OpenCode agent, communicate through MatrixFlow's authenticated coordination endpoint, exchange shared project files, and contribute to one deliverable.

This is an experimental qualification workflow. It does not modify `main`, commit agent-generated files to the repository, or claim that the design is production-ready.

## Topology

- One coordinator runner hosts a temporary Python HTTP service and a Cloudflare Quick Tunnel.
- Four separate matrix jobs each install Ollama, pull `maternion/ling-3.0-tiny:8b`, create the local alias `matrixflow-agent`, and install OpenCode under the runner temporary directory (no sudo global npm install).
- The coordinator publishes a short-lived bootstrap artifact containing only the tunnel endpoint. Each agent obtains a short-lived GitHub Actions OIDC assertion, and the coordinator verifies the repository, branch, workflow, commit, run, attempt and matching active matrix job before issuing that agent a private session key. No shared agent bearer token is placed in the bootstrap artifact.
- Agents use per-agent HMAC-signed HTTPS requests through the tunnel. Each request binds the HTTP method, exact path, timestamp, one-use nonce and body digest. Session keys are kept in the runner's temporary directory and are not uploaded as artifacts.
- The coordinator waits for all four agents and uploads the collected shared workspace and message log as a final artifact.

The coordinator and agent jobs intentionally run concurrently. The coordinator must remain alive while agents work; making agents depend on coordinator job completion would create a deadlock because GitHub-hosted jobs do not share a process or filesystem.

## Agent assignments

| Runner | Responsibility | Expected shared deliverables |
|---|---|---|
| 01 | Architecture and data model | `agent-01/architecture.md`, `agent-01/schema.json` |
| 02 | Python implementation | `agent-02/ledger.py`, `agent-02/cli.py` |
| 03 | Tests and edge cases | `agent-03/test_ledger.py`, `agent-03/edge-cases.md` |
| 04 | Independent review | `agent-04/review.md` and integration recommendations |

Agents are instructed to read peer messages/files, publish progress, and report actual validation commands and outcomes. The model must not claim a test ran unless it ran locally.

## Coordinator API

All routes require `Authorization: Bearer <random-token>`.

- `GET /health` — minimal unauthenticated process liveness only; it reveals no run or agent state.
- `POST /register` — validate a GitHub Actions OIDC assertion and active matrix job, then issue one role-scoped session key.
- `GET /status` — authenticated agent/admin view of the generation and every agent state.
- `POST /heartbeat` — renew the agent's short lease.
- `POST /state` — report STARTING, WORKING, WAITING, PROCESSING, COMPLETED, or FAILED.
- `GET /messages` and `POST /messages` — read and append agent messages.
- `GET /files/<relative-path>` and `POST /files` — read/write shared deliverables.
- `POST /complete` and `POST /fail` — terminal agent result.

All routes except the minimal `/health` and OIDC admission are protected. The file service rejects absolute paths and traversal attempts. The coordinator remains an ephemeral, per-run service; it is not a durable production queue.

## Communication circuit, leases and generation reset

The coordinator treats this run as one fenced generation. The random generation epoch is created once by the coordinator; every admitted session and status record belongs to that epoch. A retry or new workflow attempt creates a fresh epoch and fresh agent sessions. Credentials and messages from an older attempt cannot be reused to join a new one.

The communication/authentication circuit has these layers:

1. **Identity admission:** each runner obtains a GitHub Actions OIDC assertion. The coordinator validates the signature, issuer and audience, then checks repository, ref, workflow ref, commit SHA, run ID and run attempt. It also queries GitHub Actions and requires exactly one active matrix job whose name matches that agent ID.
2. **Session authentication:** the coordinator issues a separate random key to the admitted agent. Every API request carries an HMAC-SHA256 signature over method, path, timestamp, unique nonce and body digest. The server rejects stale timestamps, invalid signatures and replayed nonces.
3. **Liveness lease:** agents renew a 45-second lease. Long-running model and OpenCode commands are wrapped by the client supervisor, which heartbeats and checks generation state while the child process is running. Three consecutive communication failures open the client circuit and terminate the child.
4. **Progress state:** each agent reports its current state and detail. A WAITING state has a 300-second deadline. Other nonterminal states have a 900-second no-progress deadline.
5. **Generation supervisor:** the coordinator allows 480 seconds for all four agents to register and 1,800 seconds for the whole generation. A failed agent, expired lease, timed-out wait/state, missing registration deadline or coordinator loss aborts the generation. Once aborted, all sessions are fenced, active peers are told to stop, and the matrix uses fail-fast to cancel sibling agent jobs.
6. **Fresh retry:** a failed generation is not partially repaired. Start a new workflow run/attempt so the coordinator creates a fresh epoch and all four runners re-authenticate. No old agent or task state is silently carried forward.

This specifically prevents an agent from waiting forever for a peer that has crashed or never started. A dependency wait checks the shared mission status and dependency state on every poll; a failed/expired peer causes immediate exit rather than consuming the full wait budget.

The coordinator keeps an in-memory event/message history for the current run and exports its final state and messages as workflow artifacts. Durable queues, result replay, controller failover and resumption of work across new GitHub runs are not claimed by this experiment. The test is fail-fast and fail-closed, not a persistent scheduler.

## Verification gates

A successful run must establish all of the following:

1. Four distinct matrix jobs execute on separate GitHub-hosted runner VMs.
2. Each runner starts its own Ollama service, loads the intended 8B model, and reports the model available.
3. OpenCode installs without requiring root and can invoke its shell tool.
4. Agents authenticate to the coordinator; an unauthenticated health request is rejected.
5. Messages and files are exchanged between different agents through the tunnel.
6. Each agent publishes its assigned deliverable and registers completion.
7. The coordinator collects the shared workspace and message log.
8. The final artifact contains all expected outputs; tests are independently rerun against the integrated result before any production claim.

A green workflow alone is not enough if an agent failed to publish its deliverable or the shared project does not pass its tests.

## Run it

Open the [MatrixFlow repository](https://github.com/pirateal/MatrixFlow), select branch `matrixflow-agent-collaboration-v1`, open Actions, select **MatrixFlow Four-Runner Agent Collaboration**, and choose **Run workflow**.

Expected artifacts:

- `matrixflow-collaboration-bootstrap` — temporary endpoint/token bootstrap; one-day retention.
- `matrixflow-collaborative-project` — combined deliverables and message log; thirty-day retention.
- `matrixflow-collaboration-agent-01` through `-04` — per-runner OpenCode logs and metadata.

## Limitations and security

- GitHub-hosted runners are ephemeral. Local model weights are downloaded independently on each runner; this is not shared RAM or shared model memory.
- Shared project files move through the authenticated coordinator API, not a shared POSIX filesystem.
- This first collaboration prototype uses a temporary Cloudflare Quick Tunnel with an application bearer token. It does **not** yet use MatrixFlow's qualified inner TLS 1.3, certificate pinning, MuxTunnel, worker admission, or route-policy stack. Cloudflare terminates the outer tunnel TLS and can observe this prototype's bearer token and application traffic. Use only this synthetic task and no private source, credentials, or sensitive data.
- The bootstrap artifact contains only the tunnel endpoint; no shared agent bearer token is distributed. OIDC assertions and the short-lived per-agent session keys are still sent through the temporary Cloudflare Quick Tunnel and are visible to the Cloudflare edge because this experiment does not yet wrap the HTTP API in MatrixFlow's pinned inner TLS/Mux transport.
- This is a temporary reachability bridge, not a replacement for MatrixFlow's existing authenticated internal runner network. The production-grade follow-up must integrate the existing controller-routed TLS/Mux fabric and keep Cloudflare only as an optional outer reachability edge.
- This test uses a narrow project workspace and a temporary coordinator. It does not yet prove durable queue semantics, controller failover, peer-to-peer routing, or safe unattended production code changes.
- The OpenCode agent is given shell access in an ephemeral runner. Do not add deployment credentials or production secrets to this experiment.

## Current qualification status

The workflow and coordinator are committed on the experiment branch. This is **not yet a verified successful run**. Qualification remains pending until GitHub Actions executes the workflow and the artifacts and job logs are inspected.
