# Daisy Embodied Intelligence Platform — Architecture and Roadmap

## Purpose

Daisy is an environment-independent embodied-intelligence platform. DayZ is an initial observation and NPC-integration environment, not the permanent architecture. The same perception, spatial reasoning, memory, planning and evaluation services should later consume simulator and ROS 2 robot observations.

## Current MatrixFlow implementation

The existing authenticated MatrixFlow Agent Fabric is the transport and worker coordination layer. It currently provides:

- A session-scoped coordinator and authenticated WebSocket relay.
- Primary and warm-standby worker roles for vision, spatial, reasoning and planner.
- SQLite session memory, proposal records and operator feedback.
- A Windows PyQt6 operator console and local JSONL session journal.
- A read-only observation path; sandbox proposals do not control DayZ or Windows.

Current intelligence limitations remain explicit: general YOLOv8n detections, screen-space tracking, optional Qwen reasoning, deterministic planning, and simulated allowlisted tools. DayZ-specific NPC understanding, world coordinates, autonomous in-game action, and ROS 2 integration are not yet implemented.

## Capture architecture

Capture is a source adapter, not part of the reasoning system.

| Adapter | Intended use | Status |
|---|---|---|
| Dedicated display capture (MSS) | DayZ on a separate extended display | Implemented in capture-engine branch; local test package pending CI |
| DXGI/DXcam explicit GPU/output capture | Select a specific graphics adapter and attached monitor output | Optional adapter and local preview implemented; two-GPU Windows validation pending |
| OBS WebSocket screenshot | Optional Game Capture source | Implemented in parent OBS branch |
| Visible-window desktop pixels | Basic visible-window fallback | Existing |
| Windows Graphics Capture | Window-surface capture where supported | Research / future adapter |
| DXGI Desktop Duplication | Direct display-output capture and performance experiments | Future adapter |
| Simulator-native camera/state | Unity, MuJoCo, Gazebo and Isaac environments | Future adapter |
| ROS 2 camera/sensor topics | Physical and simulated robots | Future adapter |

The recommended Windows arrangement is to keep DayZ in borderless-windowed mode on display 2 while display 1 remains available for development. DXcam can enumerate GPU devices and per-device monitor outputs so the operator can explicitly choose the adapter/output pair. The output mapping and cross-GPU path still require a physical test on the user's RTX 3060/RX 570 setup. Display capture continues independently of foreground focus, but it does not guarantee frames from a minimised game. Some games and drivers pause rendering when minimised. The capture engine therefore reports black or unchanged frames rather than treating a stale image as a live observation.

## Shared observation envelope

All source adapters should normalize into a common event envelope before entering vision:

```json
{
  "schema": "matrixflow.observation.v1",
  "session_id": "uuid",
  "sequence": 1,
  "source": {
    "kind": "display | obs | ros2_image | simulator",
    "name": "DayZ display 2"
  },
  "captured_at": "RFC3339 timestamp",
  "frame": {
    "encoding": "jpeg",
    "width": 1280,
    "height": 720,
    "data": "base64 image bytes"
  },
  "health": {
    "state": "OK | BLACK_FRAME | UNCHANGED_FRAMES",
    "age_ms": 0
  }
}
```

The current desktop and ROS 2 adapters now attach the shared `matrixflow.observation.source.v1` metadata block to the existing Agent Fabric v1 frame message. It records the source kind/name, capture backend, original source dimensions, encoded image dimensions and capture timestamp; ROS additionally records topic, optical frame ID, ROS timestamp and bounded CameraInfo. The frame payload itself remains the existing v1 message to preserve relay compatibility.

## ROS 2 integration direction

ROS 2 should be an adapter layer and robotics interface, not a replacement for MatrixFlow's existing networking fabric.

Candidate integrations:

- `sensor_msgs/msg/Image` and `sensor_msgs/msg/CameraInfo` for camera observations.
- `image_transport` for efficient image delivery inside a ROS 2 graph.
- `tf2` for coordinate-frame transforms.
- `nav_msgs/msg/Odometry` and `nav_msgs/msg/OccupancyGrid` for navigation state.
- `diagnostic_msgs` for sensor and node health.
- `rosbag2` with MCAP storage for recording and replay.
- Nav2 for navigation, MoveIt 2 for manipulation, and ros2_control for hardware interfaces.

Recommended topology:

```text
Cameras / simulator / DayZ display
             |
       Source adapters
             |
    Normalized observations
             |
   MatrixFlow authenticated fabric
             |
 Vision -> Spatial -> Memory -> Reasoning -> Planner
             |
     Human-approved action proposal
             |
 Local ROS 2 safety/controller boundary
             |
     Robot or simulator actuators
```

For physical robots, the local controller and safety system must retain immediate authority. Remote MatrixFlow agents may propose high-level goals; they must not bypass local collision limits, emergency stops, watchdogs or hardware interlocks.

## Next milestones

1. Validate the local two-display capture preview on the user's Windows machine.
2. Confirm the display remains live while the operator works on display 1.
3. Measure capture FPS, CPU use, frame age, image size and dropped frames.
4. Integrate display capture with the existing authenticated Agent Fabric.
5. Add a deterministic local observation recorder and replay tool.
6. Add DayZ-specific visual datasets and NPC/character detection evaluation.
7. Define a ROS 2 adapter on a supported Ubuntu environment and test Image/CameraInfo round trips.
8. Add simulator adapters (MuJoCo or Gazebo first; Unity ML-Agents for game-like training).
9. Evaluate LeRobot and policy-learning workflows only after observation, replay and evaluation are reliable.

## Branch and merge policy

The capture-engine implementation is developed on `matrixflow-daisy-capture-engine-v1`, based on the existing Daisy OBS capture work. It does not modify `main` and is not merged automatically. CI results and the Windows hardware test must be reviewed before integration.


## ROS 2 detection output

The ROS camera adapter publishes the existing Agent Fabric scene result to two ROS topics:

- `~/events` (`std_msgs/msg/String`) preserves the full MatrixFlow event envelope, including scene summary and sanitized camera-source metadata.
- `~/detections` (`vision_msgs/msg/Detection2DArray`) publishes tracked entities with class ID/name, confidence score, persistent screen-space track ID and image-pixel bounding box.

The Detection2DArray conversion uses the scene's `screen_size` dimensions and the source camera timestamp/frame ID when available. It does not infer depth, 3D pose, map coordinates or robot world position. The 3D pose component required by the ROS vision message uses an identity placeholder; consumers must use the 2D bounding box for geometry until an actual calibrated 3D perception stage is implemented. The ROS bridge has no actuator publisher.
