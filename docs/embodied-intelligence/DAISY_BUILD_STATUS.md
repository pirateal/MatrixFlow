# Daisy Build Status — 1 January 2027

## Branch and review

- Feature branch: `matrixflow-daisy-capture-engine-v1`
- Draft PR: #580 — [Daisy Capture Engine v1: multi-GPU capture, replay, NPC lab and ROS 2 bridge](https://github.com/pirateal/MatrixFlow/pull/580)
- PR base: `matrixflow-daisy-obs-capture-v1`
- `main` has not been changed or merged.
- The PR remains a draft while the new WebSocket integration test and user's Windows hardware checks are completed.

## Completed implementation areas

### Windows capture
- MSS physical display enumeration and dedicated display capture.
- Optional DXcam 0.3.0 / DXGI backend with explicit graphics-device and monitor-output enumeration and selection.
- Dedicated local DXGI preview app that needs no OBS, WSS endpoint or Agent Fabric server.
- Integrated operator-console modes for visible-window capture, MSS dedicated display, DXGI selected GPU/output, and OBS Game Capture.
- Optional one-click launchers for basic capture and DXGI-enabled operator console.
- Black-frame and unchanged-frame warnings. DXGI observer mode uses fresh-frame-only reads and does not intentionally forward stale frames.

### Local observation archive
- Opt-in JPEG frame recording to a local folder.
- Append-only JSONL manifest with timestamps, source, dimensions, frame health and SHA-256.
- Atomic frame writes, path checks and a default 2 GiB recording limit.
- Replay UI with frame navigation and checksum verification.

### DayZ NPC perception lab
- Manual frame annotation classes: player, infected, survivor_npc, animal, vehicle, item, structure, other.
- Normalized bounding boxes and explicit negative frames.
- YOLO-format exporter with contiguous temporal groups kept together in train/validation splits.
- Optional explicit training and validation CLIs; training does not start automatically.
- Pluggable local detector checkpoint selection in Agent Fabric vision workers.
- Ultralytics is optional; review `LICENSING.md` before installing/training or distributing weights.

### ROS 2
- ROS 2 Jazzy ament_python package for `sensor_msgs/Image` and optional `CameraInfo`.
- Existing MatrixFlow Agent Fabric v1 WSS handshake and frame envelope are reused; no new relay or transport is introduced.
- WSS endpoint is read from process environment, not printed in logs or exposed as a ROS parameter.
- Two-frame latest-value queue and one-in-flight frame response gate.
- Camera topic, optical frame ID, source timestamp and whitelisted CameraInfo metadata are carried through the vision and spatial workers to the scene event.
- Publishes complete worker/scene events on `~/events` and standard `vision_msgs/Detection2DArray` on `~/detections`.
- Detection boxes are image pixel coordinates; no 3D/world pose is inferred and no actuator command is published.

## Latest verified CI

| Component | Run | Result | What it validates |
|---|---|---|---|
| Windows capture package | [#52982094087](https://github.com/pirateal/MatrixFlow/actions/runs/52982094087) | Success | Compile, capture/display/DXGI/archive tests and ZIP artifact |
| DayZ NPC Perception Lab | [#52981705933](https://github.com/pirateal/MatrixFlow/actions/runs/52981705933) | Success | Annotation/export tests, checkpoint-selection tests, metadata sanitizer tests and lab artifact |
| ROS 2 Jazzy bridge | [#52982319991](https://github.com/pirateal/MatrixFlow/actions/runs/52982319991) | Success | colcon build, ROS node import, v1 protocol, CameraInfo and Detection2D mapping tests |
| ROS 2 relay round-trip | [#52982480837](https://github.com/pirateal/MatrixFlow/actions/runs/52982480837) | Running when documented | Fake local WebSocket server tests agent handshake, bounded frame queue, frame send, matching scene result and clean stop |

These CI runs execute on Ubuntu/ROS Jazzy. They do not validate the user's Windows GPU driver routing, actual DayZ capture, physical ROS camera or a trained NPC model.

## Available Windows artifacts

- `MatrixFlow-Agent-Operator-Console-v3-Capture` from run #52982094087.
- `MatrixFlow-DayZ-NPC-Perception-Lab` from run #52981705933.

Artifacts are temporary GitHub Actions attachments. Download them from their respective run pages while they are still retained.

## Known limits and next validation

1. Test the DXGI preview on the user's actual dual-GPU Windows desktop. Confirm which GPU/output pair corresponds to the DayZ monitor.
2. Keep DayZ borderless on the dedicated second display while testing. Minimising a game may stop rendering; no capture API can create frames the game no longer presents.
3. Measure FPS, CPU use, capture latency and frame freshness for RTX/RX GPU-output combinations.
4. Validate the new relay round-trip test and add any further reconnect fixes it exposes.
5. Test the ROS bridge with a real camera or simulator topic; optionally record with rosbag2/MCAP.
6. Collect representative DayZ sessions, annotate diverse examples, and train/evaluate a detector. No DayZ-specific model has been trained or deployed yet.
7. Evaluate simulator-native adapters (MuJoCo/Gazebo/Unity) and then ROS navigation/manipulation interfaces. Keep robot emergency stops and immediate safety control local.

## Operating recommendation

First use `run_dxgi_preview.bat` from the capture artifact to discover GPUs and outputs, then select the output driving the DayZ monitor. The tool is local-only and does not need a MatrixFlow endpoint. Keep DayZ visible in borderless mode on that display while the operator works on the primary monitor. Once local pixels are confirmed, use the full console and existing Agent Fabric endpoint.

Do not place a temporary WSS endpoint or credential in this document, source control, logs, screenshots or issues.


## Additional implementation — capture qualification

- Added `dxgi_benchmark.py` to measure new-frame delivery per enumerated GPU/output pair, including fresh FPS, no-new-frame poll ratio, capture-call and frame-interval p50/p95, black frames and unchanged-frame warnings.
- Added JSON and CSV report output plus a Windows launcher and deterministic unit tests.
- Added a DayZ background-rendering check: select the in-game **Update in Background → Graphics only** mode, verify on-focus-loss first, then test taskbar minimisation separately. The capture code deliberately does not claim that minimised rendering is guaranteed.
- The Windows capture package and test workflow passed in run [#52984760867](https://github.com/pirateal/MatrixFlow/actions/runs/52984760867). The user's actual RTX 3060/RX 570 output routing and DayZ foreground/background/minimised behavior remain pending hardware measurement.


## Additional implementation — NPC detector performance

- Added an optional local inference benchmark for an existing trained checkpoint and held-out validation images.
- CPU is the default; an NVIDIA CUDA device must be selected explicitly. It reports mean/p50/p95 latency, images per second, and detected class distribution in JSON/CSV.
- The benchmark does not train, download model weights, or deploy checkpoints. It is included in the NPC-perception package workflow and has pure summary/report tests.
- Full model benchmark still requires the user's actual checkpoint and local hardware.


## Additional implementation — ROS camera geometry consistency

- The ROS 2 bridge now rescales CameraInfo dimensions and pixel-coordinate intrinsics/projection terms (K and P matrices) when it resizes a camera image before sending it to MatrixFlow.
- Distortion coefficients and rectification rotation are retained; missing/invalid calibration dimensions cause calibration metadata to be omitted instead of advertising mismatched geometry.
- Added unit tests for focal length, principal-point and projection-translation scaling and for input immutability.
- ROS 2 Jazzy package build and protocol/Detection2D tests passed in run [#52984486945](https://github.com/pirateal/MatrixFlow/actions/runs/52984486945); a real camera/driver integration test remains required.


## Additional implementation — common observation-source metadata

- Desktop/window, OBS, MSS display and DXGI frame inputs now attach the shared `matrixflow.observation.source.v1` metadata block before entering Agent Fabric.
- ROS 2 camera input emits the same block, including source topic, camera frame ID, original source dimensions and resized encoded dimensions.
- The worker metadata sanitizer applies a whitelist, string limits and numeric bounds before forwarding source metadata into scene results.
- ROS CameraInfo K/P intrinsics are resized consistently with outgoing image pixels.
- New unit tests cover metadata whitelisting, non-finite numeric rejection and calibration scaling. The capture workflow passed in [#52984760867](https://github.com/pirateal/MatrixFlow/actions/runs/52984760867), the NPC/fabric sanitizer workflow passed in [#52984848948](https://github.com/pirateal/MatrixFlow/actions/runs/52984848948), and the ROS 2 workflow passed in [#52984486945](https://github.com/pirateal/MatrixFlow/actions/runs/52984486945).


## Current verified CI snapshot — 2027-01-01

| Component | Run | Result | Artifact |
|---|---:|---|---|
| Daisy Windows capture / replay / DXGI tools | [#52984760867](https://github.com/pirateal/MatrixFlow/actions/runs/52984760867) | Passed compile, unit tests and ZIP packaging | `MatrixFlow-Agent-Operator-Console-v3-Capture` |
| DayZ NPC annotator / YOLO export / detector benchmark / metadata sanitizer | [#52984848948](https://github.com/pirateal/MatrixFlow/actions/runs/52984848948) | Passed compile, unit tests, CLI checks and ZIP packaging | `MatrixFlow-DayZ-NPC-Perception-Lab` |
| ROS 2 Jazzy image bridge / calibration / Detection2D mapping | [#52984486945](https://github.com/pirateal/MatrixFlow/actions/runs/52984486945) | Passed package build and protocol tests | No artifact |

The Windows package artifact expires on 2027-01-07. The NPC lab artifact expires on 2027-01-07. These are short-lived CI artifacts, not permanent releases.

The feature work remains on `matrixflow-daisy-capture-engine-v1`, in draft PR #580, based on `matrixflow-daisy-obs-capture-v1`. No change has been merged to `main`.

## Still requires the user's hardware

- Select the physical GPU/output attached to the DayZ monitor and verify fresh visual frames.
- Compare DayZ visible, unfocused on display 2, and taskbar-minimised. A DXGI monitor capture can still receive the desktop after the game is minimised; it must not be mistaken for DayZ frames. Inspect the local preview while recording the labelled benchmark.
- Validate the custom NPC checkpoint only after labelled data is collected and a model is explicitly trained.
- Validate the ROS bridge against a real camera or simulator topic. Hosted Jazzy CI is not a physical-camera test.


## New Windows application — Daisy Operator Client v1

- Added a distinct `daisy_operator_client.py` application and `run_daisy_operator_client.bat` launcher; this is a new client entry point, not a renamed old executable.
- Retains the established MatrixFlow Agent Fabric v1 observer worker and its existing Live View, AI Workers, Agent Decisions, Feedback and Diagnostics panels.
- Adds a dedicated **Daisy Capture** tab that can preview the selected GPU/display locally before any remote endpoint is entered or any server is running.
- Provides explicit DXGI GPU/output discovery and selection, with MSS physical-display capture as a fallback.
- Displays fresh-frame count, image dimensions, black/frozen-frame health warnings and optional local JPEG recording (2 GiB cap, SHA-256 manifest).
- Uses the existing Agent Fabric protocol for remote observations; no parallel transport, relay or coordinator was introduced.
- Added a separate Windows package artifact `MatrixFlow-Daisy-Operator-Client-v1`, with its own launcher and install guide. Build run: [#52985572043](https://github.com/pirateal/MatrixFlow/actions/runs/52985572043) (pending at the time this note was written).
- Hardware validation remains outstanding: test the actual GPU/output driving the DayZ display, then verify visible, unfocused and minimised game behavior. Local preview is deliberately independent of the WSS session.
