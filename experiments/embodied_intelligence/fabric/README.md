# MatrixFlow Distributed Agent Fabric v1

This experiment deploys the existing MatrixFlow authenticated reverse-link pattern as a multi-worker AI runtime. It does not introduce a parallel network.

## Deployment topology

One Ubuntu 24.04 coordinator runner hosts:
- Authenticated WebSocket relay on loopback port 8765.
- Health and local authenticated shutdown listener on loopback port 8766.
- SQLite WAL session memory, event journal, feedback ledger and proposal ledger.
- A Cloudflare Quick Tunnel exposing the WebSocket endpoint as WSS.

Eight worker runners connect outbound over WSS using run-scoped GitHub Actions OIDC:
- Primary: vision, spatial, reasoning, planner.
- Warm standby: vision, spatial, reasoning, planner.

Each role has one active primary and one warm standby. The relay routes to a ready primary first and automatically uses the standby when the primary is unavailable. When the primary returns, primary routing resumes.

## Module responsibilities

| Role | Service | Input | Output |
|---|---|---|---|
| vision | CPU YOLOv8n | Image frame | Structured detections |
| spatial | ScreenSpaceTracker | Detections | Track IDs, motion, screen-space scene |
| reasoning | Ollama Qwen3.5 4B, with deterministic fallback | Scene + memory context | Scene summary and uncertainty |
| planner | Rule-based goal planner | Scene + reasoning | Approval-required tool proposal |

The controller provides memory and feedback evaluation:
- Recent scene memory is stored in SQLite and supplied to reasoning/planning.
- Human matched/incorrect/unclear feedback is recorded remotely in SQLite.
- Feedback aggregates are returned to the planner/evaluator and survive worker replacement during the current session.
- Session event records and proposals are retained in the database.
- The final database snapshot is uploaded as `mf-agent-fabric-session-state`.

The language model is not invoked for every frame. The coordinator triggers reasoning on track/region changes or after a 12-second refresh interval. Vision and spatial processing can continue between reasoning updates.

## Message flow

```text
Windows Operator Console
    -> frame
Vision primary (or standby)
    -> detections
Spatial primary (or standby)
    -> scene_result
Controller SQLite memory
    -> reasoning_request + recent context
Reasoning primary (or standby)
    -> reasoning_result
Planner primary (or standby)
    -> agent_proposal
Operator approval/rejection
    -> action_approval
Planner sandbox tools
    -> action_result
Operator feedback
    -> SQLite feedback ledger + planner evaluator
```

The shared typed event envelope is in `agent_protocol.py`. It contains event/session/task/trace IDs, source and destination roles, sequence, schema version, expiry, priority and a typed payload.

## Security and permissions

- The operator endpoint is a random 256-bit path credential. Treat the entire WSS URL as a password.
- Worker roles authenticate using GitHub Actions OIDC with role-and-tier-specific audiences.
- The relay validates repository, workflow reference and run ID claims.
- The relay health and shutdown listener binds only to 127.0.0.1; shutdown additionally requires a one-session random token.
- The event journal excludes image payloads, endpoint URLs and credential fields.
- The action allowlist is only `focus_track`, `bookmark_scene`, and `request_observation`.
- The tools mutate an in-memory simulator only. They do not inject OS/game input, access game memory, modify game files or automate anti-cheat-protected controls.
- Human approvals are required before sandbox actions execute.

## Start a server

Workflow: `.github/workflows/matrixflow-agent-fabric-live.yml`

Manual dispatch from Windows CMD using GitHub CLI:

```bat
gh auth login
gh workflow run matrixflow-agent-fabric-live.yml --repo pirateal/MatrixFlow --ref matrixflow-distributed-agent-fabric-v1 -f session_minutes=90 -f reasoning_model=qwen3.5:4b
```

The workflow also starts automatically when the workflow file is committed to `matrixflow-distributed-agent-fabric-v1`.

Download these artifacts from the active run:
- `mf-agent-fabric-bootstrap`: contains `endpoint.txt`, the private WSS session URL.
- `MatrixFlow-Agent-Operator-Console-v3`: updated Windows desktop client with remote proposal approval/rejection and remote feedback submission.
- `mf-agent-fabric-session-state`: end-of-session SQLite memory and health snapshot (retention 7 days).

The WSS address is temporary and only works while the coordinator runner and tunnel are alive. The endpoint artifact expires after one day. Do not copy the endpoint into source files, issue comments, screenshots or public logs.

## Persistence boundary

SQLite memory, queues and feedback are durable within the active coordinator session and a checkpoint is archived when the session ends. GitHub-hosted runners are temporary, so this is not yet a permanent cross-session database or always-on service. A production deployment needs a persistent controller host or a separately authenticated persistent database/object store. Do not mistake the session artifact for a live database.

## Tests

From this directory:

```bat
py -3 -m pip install websockets==12.0
py -3 -m unittest -v
```

The deployment workflow also tests the existing screen tracker and the Windows console protocol helpers.

## Known limitations

- Vision is general COCO object detection, not DayZ-specific NPC classification.
- Spatial output is screen-space tracking, not world coordinates.
- Reasoning uses Qwen3.5 4B on CPU when the model is available; otherwise the worker reports a deterministic fallback.
- Planning is currently a deterministic baseline, not a learned policy.
- Action tools remain simulated and human-approved.
- Feedback changes evaluation statistics; it does not automatically fine-tune model weights.
- The warm standby is a live replacement worker, not a second independent controller. Controller high availability and multi-controller consensus remain future work.
