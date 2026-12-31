# MatrixFlow Autonomous Intelligence Fabric v1

Branch: matrixflow-autonomous-intelligence-realtime-v1  
Parent: matrixflow-ai-swarm-workstation-v2  
Main remains untouched.

## Goal

Bring hardware discovery, AI service registration, resource-aware task allocation, agent-to-agent messages, research budgets and real-time audiovisual sessions into one coherent MatrixFlow control plane. This is an incremental control-plane foundation, not a claim that hosted runners form a persistent production cluster.

## Components in this experiment

- experiments/ai_swarm/intelligence_fabric.py: SQLite-backed worker/service inventory, bounded task submission, capability matching, leases, result validation, agent events and configurable research CPU budget.
- experiments/ai_swarm/realtime_protocol.py: short-lived participant tickets and bounded offer/answer/ICE signalling queues. It accepts signalling metadata only, never audio/video frames.
- Tests exercise resource scheduling, lease ownership, durable task state, event routing, participant authentication and signalling size limits.
- The existing service qualification branch remains the source of candidate model profiles. A model is available only after a fresh successful worker health report.

## Realtime phone/video architecture

1. The phone opens the MatrixFlow HTTPS workstation and explicitly grants camera/microphone permission.
2. An authenticated controller endpoint creates a short-lived session and issues participant tickets.
3. A WebSocket signalling channel exchanges WebRTC SDP offer/answer and ICE candidates through the controller. The reference protocol in this branch models and tests those rules; it is not yet mounted as a live HTTP/WebSocket endpoint.
4. WebRTC carries encrypted media using DTLS-SRTP. Prefer direct ICE connectivity when available. Use a separately deployed TURN service for NAT/firewall relay fallback. A hosted GitHub Actions runner is ephemeral and must not be treated as a persistent TURN/media server.
5. An AI media worker receives the negotiated stream or selected frames/audio through a permissioned media adapter. Audio is transcribed, frames are sampled for vision, and selected model/agent produces a response.
6. TTS produces the return audio track. The browser avatar animates from outgoing audio amplitude/visemes; a 2D avatar comes first, with a later 3D rig.

### Separation of planes

- MatrixFlow MuxTunnel and authenticated service registry are the control plane.
- WebRTC is the real-time media plane.
- Signalling carries only small JSON events; never proxy raw video through agent task messages.
- TURN relays encrypted media packets and does not need plaintext audio/video.
- Do not record, retain, or transmit camera/microphone data before the user starts a session. Provide camera/mic indicators, mute, camera-off, hang-up and explicit consent.
- No face recognition or identity inference is required for ordinary visual conversation. Use vision input only for the user's explicit request.

## Avatar design

Start with a lightweight browser-rendered 2D avatar: idle, listening, thinking and speaking states, with mouth movement driven by returned audio amplitude or visemes. Keep the avatar separate from the video track so the user can choose camera-only, avatar-only or both. A later 3D avatar can use a rigged GLB asset and blend-shape/viseme animation.

## Security model

- Worker identity comes from the existing authenticated MatrixFlow reverse-link session, not caller-supplied worker ID.
- Service routes are explicit allowlists; no arbitrary TCP forwarding, public Ollama ports, shell, SSH or filesystem paths.
- Agent permissions are separate for read, research, code changes, benchmark execution and deployment.
- User work has priority over background research. Research budget is configurable and capped at 20% in this experiment.
- Task leases are worker-bound and token-bound. Results and events have strict size limits.
- Session tickets are short-lived and participant-bound. SDP/ICE signalling is size-limited and routed only to the other participant.
- Camera/microphone access is browser-permission gated. Session state is ephemeral; media is not persisted by this protocol.

## Qualification status and known gaps

The v1 workflow validates Python modules and tests only. Preflight run 52945459308 passed: 15 tests passed, including durable task state, capability matching, aggregate CPU/RAM reservations, the research budget, worker/token-bound leases, agent event routing, and authenticated bounded signalling. The phone page now includes a browser-local WebRTC loopback test (offer/answer, ICE and received media tracks); it does not establish a remote MatrixFlow server call. This does not qualify real multi-runner connectivity, deployed models, an HTTP API, WebSocket signalling, WebRTC ICE/TURN traversal, remote audio/video inference, or a production avatar.

The current eight-service workflow preflight passed, but two model qualification jobs failed:
- faster-whisper import failed after a pip --user install because the runner Python environment did not expose that user site.
- Tiny-SD image generation failed because PyTorch was not installed by the Diffusers dependency list.

The packaging changes are now included on this branch: pip installs target the active Python environment, and the image profile explicitly installs PyTorch. Eight-role requalification run 52945196495 was queued at the time of this documentation update; its result must be checked before calling STT or image generation qualified.

## Next integration gates

1. Extend existing pool-control MuxTunnel with explicit authenticated service-stream metadata and service ACLs; do not replace the transport.
2. Persist service health and worker telemetry in the controller and expose a read-only dashboard API.
3. Connect the previously qualified Ling-3.0/OpenCode agent harness and existing Ollama model runners through service adapters.
4. Implement authenticated HTTPS session creation and WebSocket signalling endpoints using the tested session protocol.
5. Deploy TURN on a persistent, operator-controlled host and test phone-to-worker connectivity on mobile networks.
6. Implement audio ingest/STT, sampled-frame vision, LLM response, TTS return audio and 2D avatar animation.
7. Run end-to-end tests from an actual phone and at least one persistent x86/ARM worker pair before calling two-way A/V operational.

## Resource policy

The 20% research budget is a starting default, not a fixed fleet allocation. The scheduler should enforce it per worker, while reserving user-priority tasks and memory headroom. The current prototype applies the CPU fraction to queued research task leases; production scheduling must additionally account for concurrent service processes, memory pressure, GPU use, cache affinity, network cost and standby reservations.


## Live model + agent demo integration (2026-12-31)

The temporary preview has now been upgraded from a static A/V loopback page to a real model-backed interaction:

- `experiments/ai_swarm/demo_gateway.py` serves the Swarm Deck and a same-origin, allow-listed HTTP API. It proxies only bounded chat requests to a fixed local Ollama model; it does not expose the Ollama port, accept arbitrary model names, execute shell commands, or expose worker ports. Each request is submitted to the existing `IntelligenceFabric` SQLite broker, claimed by a registered demo worker with the `llm.chat` or `agent.run` capability, executed by the local model service, and completed against the worker-bound lease. Task status and worker identity are returned to the page; `/api/fabric/status` exposes the bounded demo registry snapshot.
- The preview workflow installs Ollama, pulls `qwen2.5:1.5b`, sends a smoke-test prompt and refuses to publish the tunnel unless the model returns non-empty text and the gateway health endpoint reports ready.
- Four role prompts are available: architect, engineer, researcher and tester. They share one model process in this demo; they are not four independently deployed agents or the existing distributed OpenCode agent runtime.
- The phone page now sends prompts to the same-origin gateway, displays actual model responses, supports browser speech recognition and speech synthesis where the browser provides them, and animates the 2D avatar while the model responds.
- Camera preview and browser-local WebRTC loopback remain local browser tests. Camera frames/audio are not sent to the model. Remote two-way A/V inference, STT service integration, remote TTS audio tracks, WebSocket signalling and TURN remain unimplemented.
- The gateway limits request size, prompt/history length and per-client request rate; exposes only health, agent catalogue and chat routes; and binds to loopback behind the temporary HTTPS tunnel.

### Verification gates

The preflight now includes five gateway HTTP integration tests using a fake Ollama-compatible endpoint. The public preview has a real-model smoke test against the actual Ollama process and a real chat request through the gateway; publication is blocked unless the response is non-empty and the MatrixFlow task lease completes. A preview URL is valid only for the lifetime of its GitHub-hosted runner (approximately 30 minutes after publication); it is not a permanent service endpoint. Never enter secrets or private data into this public temporary demo.

### Integration boundary

This demo proves that a phone browser can reach a live local model through a same-origin HTTPS gateway, submit a task to the MatrixFlow capability-aware broker, receive a worker-bound completion and display the generated response. It does not yet bridge the existing authenticated MuxTunnel worker fabric, pool registry, qualified multi-runner model services or OpenCode agent harness. The next production integration step is an allow-listed service RPC stream over the existing authenticated MuxTunnel, with worker identity binding, health/telemetry registration, user-priority scheduling and reconnect/failover. Do not expose Ollama, SSH, shell or arbitrary TCP ports to make this work.
