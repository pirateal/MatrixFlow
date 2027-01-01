# MatrixFlow Embodied Agent Control and Feedback Platform

## Objective

Turn the live DayZ observer into a reusable multi-runner perception, reasoning, agent-control and feedback platform. The first deployment remains **read-only**: it observes a game window, builds structured state, proposes decisions and evaluates outcomes. It does not inject keyboard or mouse input, inspect game memory, modify game files, or bypass anti-cheat protections.

This is an agent platform, not merely a model demo. Models are replaceable workers behind a common authenticated task protocol; the controller owns goals, policy, state, action proposals and feedback.

## Existing baseline

The `experiments/embodied_intelligence/live/` implementation already provides:

- A Windows read-only capture client.
- A coordinator WebSocket relay with a random per-session bearer path.
- GitHub Actions OIDC identity checks for the vision and spatial workers.
- A CPU YOLOv8n detector and a temporal screen-space tracker.
- Operator-supplied observation goals carried with frames through the vision and spatial stages.
- Optional authenticated registry slots for scene-understanding, reasoning and feedback workers; only vision and spatial are currently deployed.
- Frame lifecycle messages, bounded in-flight frames, backpressure, stage timeouts and health reporting.

The previous workflow had a concrete lifecycle defect: after readiness it unconditionally slept for only 900 seconds, then killed the relay and Cloudflare tunnel. Workers could still be running and reconnecting when the endpoint disappeared. The platform workflow now accepts a requested session duration (1–330 minutes), keeps the relay alive for that duration after readiness, and gives the coordinator and worker jobs compatible timeouts. A new dispatch no longer cancels an active session in the same concurrency group.

## Target multi-runner topology

| Runner role | Package / runtime | Responsibility | Output |
|---|---|---|---|
| Coordinator | Python asyncio + existing MatrixFlow relay/networking | Authentication, registry, routing, queueing, policy boundary, health | Task lifecycle and agent state |
| Vision | PyTorch CPU + Ultralytics YOLO (replaceable) | Frame/object detection | Boxes, labels, confidence, frame metadata |
| Tracking | Lightweight native/Python tracker | Associate detections across frames | Stable-ish screen-space track IDs, motion |
| Scene understanding | ONNX Runtime or llama.cpp vision-language model | Interpret selected keyframes and detection context | Scene summary with evidence/confidence |
| Reasoning | Small instruction model via llama.cpp / OpenAI-compatible API | Compare observations to goals and constraints | Structured action proposals |
| Feedback/evaluation | Python metrics + event store | Compare proposal with subsequent observation | Outcome, prediction error, confidence calibration |
| Operator console | Existing MatrixFlow Swarm Deck / observer UI | Human approval, inspect telemetry and intervene | Auditable operator decisions |

Runners are independently replaceable. The coordinator must not assume every role is connected at startup. A worker advertises its role, protocol version, model/runtime, capabilities and readiness; the router dispatches only to a compatible healthy worker. The current relay accepts optional `scene`, `reasoning` and `feedback` identities for discovery, but these roles do not yet have an inference/task route.

## Control and feedback loop

1. **Observe:** capture a frame and assign a unique observation ID.
2. **Perceive:** vision worker returns detections with coordinates, class labels and confidence.
3. **Track:** tracking worker associates detections over time. Track identity is approximate and may change after occlusion or camera movement.
4. **Understand:** optional scene model produces a grounded summary and references the observations it used.
5. **Plan:** reasoning worker receives structured state, current goal, constraints and recent outcomes; it returns a typed proposal, not an executable command.
6. **Gate:** controller validates schema, freshness, confidence, policy and operator-approval requirements.
7. **Observe outcome:** a later frame or explicitly supported telemetry records what happened.
8. **Evaluate:** compare expected and observed outcomes; record success/failure, latency, confidence and evidence. Use this feedback to improve prompts, thresholds, routing and model selection.

For the DayZ demonstration, the action layer stops at recommendations and operator-visible suggestions. A later physical-robotics integration would require a separate safety case, simulation, emergency stop and explicit operator authorization; it must not inherit game-specific assumptions.

## Package strategy

Keep the first boot lean and CPU-compatible:

- **Vision:** current YOLOv8n CPU path as the baseline. Evaluate newer detectors only after licensing, accuracy and CPU latency are measured. Ultralytics distributions may impose AGPL/commercial licensing obligations; review the exact selected version and use case before shipping.
- **Tracking:** keep the current screen-space tracker as baseline; compare ByteTrack/BoT-SORT and lightweight optical-flow assistance on recorded clips.
- **Scene understanding:** add a small VLM as an optional worker, not a mandatory boot dependency. Benchmark model weights, vision encoder, RAM and per-keyframe latency on actual Ubuntu x86-64 and ARM64 runners before selecting a default.
- **Reasoning:** start with a small tool-capable text model that consumes structured JSON. Keep inference behind a model adapter so local llama.cpp, Ollama and compatible hosted endpoints can be swapped.
- **Feedback:** use an append-only event format first; persist session summaries and evaluation datasets as workflow artifacts. Do not make a transient runner's local disk the system of record.

Do not install every model on every runner. Assign one model/runtime profile per worker role and advertise capabilities at registration. Route large/slow VLM requests only for selected keyframes or when uncertainty warrants escalation.

## Reliability requirements

- Reuse MatrixFlow's existing authenticated reverse-link, mux and routing work where appropriate; do not create a parallel network stack.
- Worker identity is role-scoped and run-scoped using GitHub OIDC. The agent session URL is a bearer credential and must stay in the short-retention artifact; never print it in logs, issue comments or chat.
- Independent reconnect with exponential backoff and jitter; readiness is withdrawn on disconnect and restored only after a new authenticated handshake.
- Heartbeats, last-seen timestamps, worker generation IDs, per-role health and stale-worker eviction.
- Bounded queues and explicit backpressure; never let a slow model create unbounded memory growth.
- Every task has an observation ID, deadline, stage, attempt and terminal status. Late and duplicate results are ignored or recorded as stale.
- Retry only idempotent work. Preserve original observation IDs across retries.
- Health endpoints expose readiness and metrics, never credentials.
- Session duration is explicit and bounded. GitHub-hosted runners are temporary development infrastructure, not a production always-on service. A durable deployment will need a persistent host or managed compute plus a stable authenticated tunnel/domain.

## Acceptance tests before calling it operational

1. Relay starts and health reports booting without leaking the session credential.
2. Vision and tracking workers register independently; either may restart without restarting the coordinator.
3. A worker disconnects, health changes to degraded, then reconnects and becomes ready.
4. A test frame completes end-to-end and returns detections, tracks and measured pipeline latency.
5. Duplicate frame IDs, late results, oversized messages and queue saturation are handled deterministically.
6. A worker crash produces a bounded delivery error, not a hung frame.
7. The configured session duration is honoured; relay does not terminate after a hard-coded 15-minute sleep.
8. The agent controller produces a typed proposal and the feedback stage records the later observed outcome.
9. CPU-only x86-64 and ARM64 worker profiles pass the same protocol tests.

## Current implementation boundary

This branch repairs the immediate relay lifetime defect and documents the target architecture. It does not yet claim that VLM, reasoning, autonomous action execution, or outcome learning have been deployed. Those are separate increments to implement and benchmark after the reliable multi-runner transport is verified.
