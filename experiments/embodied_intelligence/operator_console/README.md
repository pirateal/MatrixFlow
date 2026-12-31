# MatrixFlow Agent Operator Console v3

A PyQt6 Windows desktop console for the existing MatrixFlow embodied-observer WebSocket protocol.

## Included features

- Read-only capture of a selected visible Windows application window.
- Secure WebSocket connection using the temporary per-session endpoint from the coordinator artifact.
- Existing protocol v1 compatibility: agent hello/registered handshake, status requests, frame uploads, module status, frame acknowledgements, delivery errors and scene results.
- Annotated live preview with tracked bounding boxes and IDs.
- Dynamic worker registry (it displays every role reported by the relay; the current relay reports vision and spatial).
- Operator-defined session objective carried with every frame and returned scene record.
- Agent decision feed for future `agent_proposal`, `action_proposal`, `decision` and `feedback_result` protocol events.
- Local JSONL observation and human feedback journal in `Documents\MatrixFlowSessions`.
- Session URL is masked by default and is never written into the local session log.
- Reconnect with exponential backoff and bounded frame deadlines.

## Install on Windows

1. Extract the `MatrixFlow-Agent-Operator-Console-v3` artifact into a folder.
2. Double-click `run_operator_console.bat`.
3. The launcher creates a local `.venv`, installs the pinned WebSocket plus GUI/capture dependencies, and opens the console.
4. Start DayZ (or another visible window), select the window and refresh the list.
5. Start the MatrixFlow workflow from GitHub Actions, then download its private `mf-ei-bootstrap` artifact.
6. Paste the complete endpoint from `endpoint.txt` into the masked endpoint field and click **START OBSERVATION**.

The endpoint is a temporary bearer credential. Do not share it in chat, screenshots, source files, issue comments or logs. It is held only in client process memory and is not saved by this client.

## Local setup commands (Windows CMD)

From the extracted folder:

```bat
py -3 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python matrixflow_operator_console.py
```

Alternatively, double-click `run_operator_console.bat`.

## Start the remote server

The coordinator workflow is `.github/workflows/matrixflow-embodied-live-url-auth.yml`.

Using GitHub CLI from Windows CMD:

```bat
gh auth login
gh workflow run matrixflow-embodied-live-url-auth.yml --repo pirateal/MatrixFlow --ref embodied-live-url-auth -f session_minutes=60
```

Then open the workflow run in GitHub Actions and wait for the `mf-ei-bootstrap` and `MatrixFlow-Agent-Operator-Console-v3` artifacts. The first artifact contains the session endpoint; the second contains the Windows client. Do not publish or paste the endpoint into GitHub comments.

GitHub-hosted runners are temporary. The session ends after the selected duration or if a required runner/job fails.

## Feedback journal

Each successful scene result is written as one JSON object per line. The **Feedback** tab lets the operator label the latest scene as prediction matched, prediction incorrect or unclear and add a note. These are local annotations for later evaluation. This client does not automatically train a model or send labels to a remote worker.

## Current server capabilities and limits

The current v1 relay routes:
1. Windows agent frames (including the operator objective) to the vision worker.
2. Vision detections and objective context to the spatial worker.
3. Spatial scene results back to the Windows agent.

The relay registry recognises optional authenticated `scene`, `reasoning` and `feedback` roles and reports their advertised capabilities. Those roles are not yet backed by deployed worker jobs or task routes; only vision and spatial are currently implemented and required for a complete scene result.

The current workers are a general YOLOv8n detector and a screen-space tracker. They do not provide DayZ-specific NPC classification, true world coordinates, scene-language reasoning, or autonomous action execution. The v3 client has UI support for future worker and agent-proposal events, but no future AI services are claimed as deployed.

This client is read-only: no keyboard/mouse injection, no game-memory access, no game-file modification and no anti-cheat bypass. Agent proposals, if later provided by the server, are displayed for human review only.
