# MatrixFlow Embodied Agent Sandbox v1

This is the first executable agent layer for the embodied-observer experiment. It is deliberately independent of the live relay and Windows observer client so that reasoning, permissions, and feedback can be tested without risking the game or desktop.

## Pipeline

`scene_result JSON -> track memory -> event/uncertainty analysis -> reasoner -> action proposal -> human approval -> sandbox tool -> feedback ledger`

### Modules

- **Track memory:** keeps track IDs across frames, detects movement, missing tracks and reappearance.
- **Overlap analysis:** detects materially overlapping bounding boxes and marks the scene uncertain instead of pretending identities are reliable.
- **Reasoner interface:** deterministic `RuleReasoner` baseline. A model-backed reasoner can later implement the same interface (local Ollama/llama.cpp first; remote API optional).
- **Proposal manager:** creates unique, reviewable proposals with rationale and confidence.
- **Permission gate:** proposals do not execute automatically. The caller must explicitly approve a pending proposal. Rejected/unknown/replayed proposals cannot execute.
- **Sandbox tools:** `focus_track`, `bookmark_scene`, and `request_observation` only mutate local in-memory simulator state. No shell, network, OS input, game input, or filesystem control is exposed as an agent tool.
- **Feedback ledger:** records matched / incorrect / unclear labels and calculates per-class reliability. This is evaluation metadata, not model training.
- **Local JSONL journal:** strips common endpoint/credential fields before writing events.

## Run locally

From this directory:

```bat
py -3 agent_runtime.py path\to\scene_result.json
```

To demonstrate one approved action in the in-memory simulator:

```bat
py -3 agent_runtime.py path\to\scene_result.json --approve-first
```

Run tests:

```bat
py -3 -m unittest -v
```

The input is a saved `scene_result` JSON object with an `objects` array. A minimal object includes `track_id`, `class`, `bbox` and `confidence`.

## First test matrix

1. **Stable identity:** same track ID in consecutive frames; expect one memory entry and movement events when its box moves.
2. **Overlapping objects:** two boxes with substantial intersection; expect an overlap event, uncertainty warning, and a request-observation proposal.
3. **Disappearance/reappearance:** omit a track for a frame, then restore its ID; expect missing and reappeared events without silently creating a new identity.
4. **Action gate:** observe a scene; verify no tool state changes before approval; approve once; verify simulated state changes; replay must fail.
5. **Permission boundary:** attempt an unlisted tool such as `run_shell`; expect `PermissionError`.
6. **Human feedback:** add matched and incorrect labels; verify class reliability changes.
7. **Journal hygiene:** verify token/endpoint-like fields are not written.

## Current limits and next integration

- The baseline reasoner is deterministic, not an LLM. The `Reasoner` protocol is the seam for a local model adapter.
- The agent consumes scene JSON; it does not yet subscribe to the live WebSocket relay.
- Tool execution is simulation-only. It does not control DayZ, Windows, mouse, keyboard, or another process.
- Feedback is stored as evaluation counts; no model weights are updated.
- The current overlap check is a conservative bounding-box heuristic, not a re-identification model.

Next stages: connect a local model adapter behind `Reasoner`; expose agent proposals and approval/rejection through the operator console; route feedback records to an evaluation worker; then build a separate synthetic environment with safe simulated movement and task objectives. Only after repeatable tests should any additional environment controls be considered, with explicit permissions and a human stop control.
