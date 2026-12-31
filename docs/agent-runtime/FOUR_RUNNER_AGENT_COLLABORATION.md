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
- The coordinator publishes a short-lived bootstrap artifact containing the tunnel endpoint and a random bearer token. Agent jobs poll the current run's artifact list until it is available.
- Agents use authenticated HTTPS requests through the tunnel for messages, shared files, and completion registration.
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

- `GET /health` — authenticated liveness probe.
- `GET /status` — completed-agent count and IDs.
- `GET /messages` — recent agent messages.
- `POST /messages` — append an agent message; JSON fields `agent` and `text`.
- `GET /files/<relative-path>` — read a shared workspace file.
- `POST /files` — write a shared workspace file; JSON fields `path` and `content`.
- `POST /complete` — register a completed agent; JSON field `agent`.

The file service rejects absolute paths and traversal attempts. The coordinator is intentionally ephemeral and its in-memory message/completion state is not a durable production queue.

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
- The bootstrap artifact contains a bearer token. It is restricted to repository workflow artifact access, has one-day retention, and must not be made public or printed in logs.
- This is a temporary reachability bridge, not a replacement for MatrixFlow's existing authenticated internal runner network. The production-grade follow-up must integrate the existing controller-routed TLS/Mux fabric and keep Cloudflare only as an optional outer reachability edge.
- This test uses a narrow project workspace and a temporary coordinator. It does not yet prove durable queue semantics, controller failover, peer-to-peer routing, or safe unattended production code changes.
- The OpenCode agent is given shell access in an ephemeral runner. Do not add deployment credentials or production secrets to this experiment.

## Current qualification status

The workflow and coordinator are committed on the experiment branch. This is **not yet a verified successful run**. Qualification remains pending until GitHub Actions executes the workflow and the artifacts and job logs are inspected.
