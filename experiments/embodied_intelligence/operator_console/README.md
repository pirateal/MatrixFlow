# MatrixFlow Agent Operator Console v3

A PyQt6 Windows desktop console for the existing MatrixFlow embodied-observer WebSocket protocol.

## Included features

- Read-only capture of a selected visible Windows application window.\n- Dedicated physical-display capture for a second monitor, with local preview and frame-health diagnostics.
- Optional DXGI capture with explicit graphics-device and monitor-output selection for multi-GPU workstations.\n- Standalone local capture tester (`run_capture_preview.bat`) that works without a server endpoint or OBS.\n- Optional local frame recording and SHA-256 verified replay (`run_replay.bat`).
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
3. The launcher creates a local `.venv`, installs the pinned WebSocket plus GUI/capture dependencies, and opens the console.\n4. To test capture before starting any server, run `run_capture_preview.bat` and select the monitor hosting DayZ. Optionally enable local frame recording. Replay archives with `run_replay.bat`. Run `run_dxgi_preview.bat` to test an explicit GPU/output locally. For the integrated client, select **Dedicated display (MSS)** or install `requirements-dxgi.txt` and select **DXGI capture (select GPU + output)**.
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

For the distributed AI fabric deployment, use `.github/workflows/matrixflow-agent-fabric-live.yml` on branch `matrixflow-distributed-agent-fabric-v1`. The earlier `matrixflow-embodied-live-url-auth.yml` workflow remains the vision/spatial-only observer.

Using GitHub CLI from Windows CMD:

```bat
gh auth login
gh workflow run matrixflow-agent-fabric-live.yml --repo pirateal/MatrixFlow --ref matrixflow-distributed-agent-fabric-v1 -f session_minutes=90 -f reasoning_model=qwen3.5:4b
```

Then open the workflow run and download `mf-agent-fabric-bootstrap` (private WSS endpoint) and `MatrixFlow-Agent-Operator-Console-v3` (updated Windows client). The session database is archived at the end as `mf-agent-fabric-session-state`. Do not publish or paste the endpoint into GitHub comments.

GitHub-hosted runners are temporary. The session ends after the selected duration or if a required runner/job fails.

## Feedback journal

Each successful scene result is written as one JSON object per line. The **Feedback** tab lets the operator label the latest scene as prediction matched, prediction incorrect or unclear and add a note. When connected to Agent Fabric, the client submits the label to the controller's SQLite feedback ledger and planner evaluator as well as saving a local copy. These annotations change evaluation statistics; they do not automatically train a model.

## Current server capabilities and limits

The current v1 relay routes:
1. Windows agent frames (including the operator objective) to the vision worker.
2. Vision detections and objective context to the spatial worker.
3. Spatial scene results back to the Windows agent.

The distributed Agent Fabric workflow adds primary and standby worker pairs for `vision`, `spatial`, `reasoning` and `planner`. The controller also provides SQLite short-term memory, proposal state and feedback aggregation. The current server is session-scoped and exports a database checkpoint at the end of the run.

The current workers are a general YOLOv8n detector and a screen-space tracker. They do not provide DayZ-specific NPC classification, true world coordinates, scene-language reasoning, or autonomous action execution. The operator console receives reasoning updates and agent proposals, and can approve or reject the allowlisted sandbox operations. The current planner and tool execution are deterministic/simulated; DayZ-specific reasoning and real environment control are not deployed.

This client is read-only: no keyboard/mouse injection, no game-memory access, no game-file modification and no anti-cheat bypass. Agent proposals, if later provided by the server, are displayed for human review only.
\n## Dedicated display capture\n\nSee `CAPTURE_ENGINE_SETUP.md`. The recommended arrangement is DayZ in borderless windowed mode on display 2 while the primary display remains available for development. The local preview utility has no network dependency. Minimising DayZ may still pause rendering; capture health reports black or unchanged frames rather than claiming a live feed.\n
## Observation archive

See `RECORDING_AND_REPLAY.md` for opt-in local JPEG recording, a SHA-256 manifest and a visual replay utility. This works without a live Agent Fabric session.

## ROS 2 camera adapter

The optional ROS 2 ament package is in `experiments/embodied_intelligence/ros2_bridge`. It accepts `sensor_msgs/Image` and optional `CameraInfo`, then sends observations over the existing MatrixFlow Agent Fabric protocol. See its README and the separate ROS Jazzy CI workflow. It does not create a replacement networking fabric or send robot actuator commands.

DXGI uses the optional stable DXcam 0.3.0 adapter. Install it only when needed: `python -m pip install -r requirements-dxgi.txt`. `run_dxgi_preview.bat` provides a local-only GPU/output test.

For the integrated Daisy client with the optional DXGI backend preinstalled, run `run_operator_console_dxgi.bat`. The regular `run_operator_console.bat` remains lean and does not install the optional DXcam dependency.


## Multi-GPU capture benchmark

To compare your NVIDIA and AMD graphics outputs before starting Daisy, run:

```bat
run_dxgi_benchmark.bat --duration 10 --warmup 1 --target-fps 60 --poll-hz 240
```

The report contains fresh-frame rate, no-new-frame poll ratio and capture latency percentiles for each detected GPU/output pair. It writes JSON and CSV files under `Documents\MatrixFlowSessions`. See `CAPTURE_ENGINE_SETUP.md` for DayZ background rendering checks and interpretation.
