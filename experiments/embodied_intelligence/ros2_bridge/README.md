# MatrixFlow Daisy ROS 2 Image Bridge

This is an optional ROS 2 `ament_python` package. It adapts a ROS camera topic to the existing MatrixFlow embodied Agent Fabric frame protocol. It does not create another network, relay, or coordinator.

## Data path

```text
ROS 2 sensor_msgs/Image
       |
    cv_bridge
       |
RGB conversion + bounded resize + JPEG
       |
MatrixFlow Agent Fabric v1 frame envelope
       |
Existing authenticated WSS endpoint
       |
Vision -> Spatial -> Reasoning -> Planner
       |
ROS 2 ~/events topic (status / scene / proposal messages)
```

Optional `sensor_msgs/CameraInfo` input is attached as source metadata, including the calibration matrices and optical frame identifier. When the bridge downsizes an image to `max_width`, it scales the CameraInfo width/height and pixel-coordinate terms in the K and P matrices to match the delivered image. Distortion coefficients and rectification rotation remain unchanged. Invalid or missing calibration dimensions are omitted rather than sending mismatched intrinsics. The image timestamp and frame ID are preserved in metadata and passed through the vision and spatial workers into the returned scene event. The shared `matrixflow.observation.source.v1` block also records source kind, topic, original dimensions and encoded dimensions, so ROS camera observations and desktop/game capture share a source-provenance contract. A bounded whitelist drops arbitrary source fields and caps the camera metadata payload. The image frames are sent using the existing Agent Fabric agent handshake and `type=frame` message; the bridge does not require a protocol fork.

## Build on Ubuntu with ROS 2 installed

Use a ROS 2 distribution supported by your Ubuntu release and source its environment first. Example setup:

```bash
sudo apt install python3-colcon-common-extensions python3-pil python3-websockets
sudo apt install ros-$ROS_DISTRO-cv-bridge ros-$ROS_DISTRO-sensor-msgs ros-$ROS_DISTRO-std-msgs
mkdir -p ~/daisy_ros2_ws/src
cd ~/daisy_ros2_ws/src
# Copy the matrixflow_daisy_ros2 package folder here.
cd ~/daisy_ros2_ws
colcon build --symlink-install --packages-select matrixflow_daisy_ros2
source install/setup.bash
```

## Configure credentials without putting them in launch files

Set the temporary authenticated MatrixFlow endpoint in the process environment. Do not put it in a ROS parameter YAML committed to source control, shell history, bag files, logs or screenshots.

```bash
read -rsp "MatrixFlow endpoint: " MATRIXFLOW_WS_ENDPOINT
export MATRIXFLOW_WS_ENDPOINT
echo
ros2 launch matrixflow_daisy_ros2 daisy_image_bridge.launch.py \
  image_topic:=/camera/image \
  camera_info_topic:=/camera/camera_info \
  max_fps:=2.0 max_width:=1280
```

The endpoint field is intentionally not printed in logs. The bridge accepts external `wss://` endpoints; cleartext `ws://` is restricted to loopback testing only. The temporary endpoint must be obtained from an active MatrixFlow Agent Fabric deployment and expires with that session.

## Topics and parameters

| Name | Direction | Purpose |
|---|---|---|
| `image_topic` | Subscribe | `sensor_msgs/msg/Image` camera frames |
| `camera_info_topic` | Optional subscribe | `sensor_msgs/msg/CameraInfo` calibration |
| `~/events` | Publish | MatrixFlow worker status, scene and agent events as JSON strings |
| `~/detections` | Publish | Standard `vision_msgs/msg/Detection2DArray` with class, confidence, track ID and pixel bounding box |

Parameters: `image_topic`, `camera_info_topic`, `goal`, `max_width`, `jpeg_quality`, `max_fps`. The endpoint is read only from the `MATRIXFLOW_WS_ENDPOINT` process environment variable, not exposed as a ROS parameter, to reduce accidental disclosure through ROS parameter inspection. The sender queue holds at most two frames and drops the oldest frame when overloaded so camera acquisition is not blocked by a slow remote worker.

## Test protocol helpers without ROS 2

From the repository root:

```bash
PYTHONPATH=experiments/embodied_intelligence/ros2_bridge python -m unittest discover \
  -s experiments/embodied_intelligence/ros2_bridge/test -v
```

This checks endpoint policy, v1 frame compatibility and CameraInfo metadata conversion. A real ROS node build and hardware camera test still require a ROS 2 installation and camera topic.

## Recording and replay

Use the ROS 2 recorder for sensor-native recordings. The MCAP storage plugin is the preferred portable bag format when available:

```bash
ros2 bag record -s mcap /camera/image /camera/camera_info
ros2 bag play -s mcap <bag-directory>
```

The MatrixFlow local JPEG archive/replay tool remains useful for desktop/display capture. MCAP retains native ROS messages and timestamps and is the preferred record format for a ROS sensor graph.

## Safety

The node subscribes to camera topics and sends observations. It publishes perception results on `~/detections` using the standard ROS `vision_msgs/Detection2DArray` type. Bounding boxes and scores are screen/image-space only. The adapter does not estimate 3D world positions, publish actuator commands, control a robot, set velocities or bypass local safety controllers. Robot motion and emergency-stop authority must remain local to the robot.
