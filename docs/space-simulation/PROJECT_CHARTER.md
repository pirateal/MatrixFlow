# MatrixFlow AI Space Simulation — Project Charter

**Status:** Active experimental project  
**Branch:** `matrixflow-ai-space-simulation-v1`  
**Repository:** `pirateal/MatrixFlow`  
**Working title:** MatrixFlow Space Command  
**First milestone:** A persistent, observable, AI-directed orbital megastructure and spacecraft vertical slice.

## Vision

Build an original, large-scale science-fiction space simulation inspired by the sense of scale, ship variety, cockpit immersion, and systemic simulation found in games such as Star Citizen. The project may feature a colossal spherical orbital installation, fleets, hangars, docking, internal industrial spaces, autonomous crews, communications, missions, and a small player/observer spacecraft.

All names, designs, environments, models, textures, sounds, writing, and lore must be original or properly licensed. Do not copy Star Wars or Star Citizen protected assets, trademarks, characters, or distinctive designs. "Death Star-scale" is a scale reference, not a request to reproduce the Death Star.

## Product principles

1. **Living simulation before cinematic spectacle.** Every visible system should have a defined state and behaviour.
2. **AI with bounded authority.** Agents propose and execute actions through typed tools, permissions, safety limits, and auditable events.
3. **Human observer first.** The first playable experience lets the user observe the station and nearby traffic from a small spacecraft, with later direct piloting.
4. **Distributed by design, locally runnable.** The simulation must run on a normal desktop in reduced mode; remote MatrixFlow workers add AI, planning, asset generation, tests, and larger-scale simulation.
5. **Deterministic core, probabilistic agents.** Physics, navigation constraints, economy, and state transitions should be testable and reproducible. LLMs issue intents; deterministic services validate and enact them.
6. **Persistent project state.** Code, design decisions, test results, generated manifests, and milestones live in GitHub. Large binary assets use an explicit asset-storage policy; do not commit huge generated files blindly.
7. **Fail and recover.** Workers heartbeat, checkpoint, report structured results, and can be replaced or retried without corrupting the project.
8. **No false claims of continuous operation.** Work continues between conversations only when an actual workflow, automation, or persistent agent is configured and running.

## Reuse existing MatrixFlow infrastructure

Before building new infrastructure, inspect and reuse:
- Authenticated reverse-link / MuxTunnel networking and routing.
- HardwarePool and pool-fabric worker registration, health, and task execution.
- Existing controller, durable-queue, reconnect, and artifact/checkpoint patterns.
- Local Ollama / OpenAI-compatible model endpoints and the existing agent-harness experiments.
- Existing mobile Swarm Deck / observer-console patterns where useful.

Do not create a parallel networking stack, do not use Tailscale, and keep compatibility focused on Ubuntu x86-64 and Ubuntu ARM64 for hosted workers. Desktop client support can be developed separately.

## Initial system architecture

### Simulation runtime
Owns authoritative world state, time progression, physics integration, entity lifecycle, collision queries, navigation constraints, and deterministic event processing.

### World model
Represents star systems, orbital bodies, megastructures, station sectors, rooms, hangars, docking ports, ships, components, crew, factions, resources, and missions. Use stable IDs and versioned schemas.

### AI agent runtime
Specialist agents include:
- Command / orchestration
- Fleet operations
- Ship pilot and navigation
- Station operations and engineering
- Crew and civilian behaviour
- Communications and dispatch
- Mission director / event generation
- Observer / explanation

Agents communicate through structured messages and tool calls. They do not directly mutate arbitrary world state. Commands pass through validation, policy, simulation services, and event logging.

### Communications
Use the existing MatrixFlow authenticated fabric where suitable. Define message envelopes, identity, roles, capabilities, correlation IDs, expiry, retries, idempotency, and audit records. Separate in-world radio fiction from the real secure agent transport.

### Rendering and client
Evaluate Unreal Engine, Unity, and Godot against visual quality, procedural world generation, large scenes, physics, AI integration, headless/server operation, Linux/Windows support, licensing, build automation, and the ability to ship a small observer/pilot client. Do not commit to a custom renderer until an engine spike demonstrates a concrete need.

### Asset pipeline
Prefer procedural generation for original station modules, hulls, interiors, terrain, and props. Keep source parameters, generation scripts, licenses, and deterministic seeds. AI-generated imagery may guide concepts but is not automatically a production-ready 3D asset.

## Vertical-slice milestones

### S0 — Project foundation
- This charter and architecture record.
- Engine evaluation with a documented decision.
- Define coordinate system, units, simulation tick policy, entity IDs, and save format.
- Establish asset licensing and size policy.

### S1 — First visible world
- One small starfield scene.
- One original orbital megastructure exterior with readable scale cues.
- One original small player/observer spacecraft.
- Camera modes: chase, cockpit/bridge, and free observer.
- Basic ship movement and collision boundaries.
- Repeatable desktop launch instructions and a smoke test.

### S2 — Station and traffic simulation
- Station sectors, hangars, docking ports, and traffic lanes.
- Several distinct spacecraft archetypes.
- Deterministic navigation, approach, docking, and undocking.
- Visible status and event feed.

### S3 — AI operations
- Controller plus specialist agents.
- Local model adapter with deterministic fallback behaviours.
- Typed command API, permissions, event audit, and replay.
- AI ships execute patrol, cargo, escort, and maintenance tasks.

### S4 — Communications and distributed workers
- Integrate existing MatrixFlow secure fabric.
- Worker registration, heartbeat, task lease, checkpoint, retry, and failover.
- Agent-to-agent messages and in-world radio events.
- Run a multi-worker scenario and verify message integrity and recovery.

### S5 — Living megastructure
- Station power, life support, manufacturing, logistics, repairs, crew routines, and incidents.
- Dynamic mission/event director.
- Save/load and long-running simulation soak tests.

### S6 — Expansion
- More ships, station interiors, planets/moons, exploration, factions, economy, combat sandbox, and user piloting.
- Scale simulation independently from rendering and LLM inference.

## Delegation model

Use a controller to issue small, independently testable tasks to runners. Candidate workstreams:
1. Engine research and minimal scene spike.
2. World schema and deterministic simulation core.
3. Procedural station / spacecraft asset pipeline.
4. AI agent API and local-model adapter.
5. MatrixFlow transport integration and worker reliability.
6. Observer UI, cockpit, and telemetry.

Each task must specify branch/worktree ownership, inputs, output paths, acceptance tests, timeout, checkpoint format, and cleanup. Avoid multiple agents editing the same files. Collect patches and test reports before integration. Retry only after classifying the failure; preserve logs and attempt IDs.

OpenCode, Claude Code, and other coding agents are optional adapters, not assumptions. Verify tool availability, authentication, and cost/permission boundaries before dispatching them. Never expose API keys, tunnel tokens, or private endpoints in logs, commits, artifacts, or generated documentation.

## Development controls

- Work only on isolated feature branches.
- Keep `main` untouched.
- Never merge or deploy without explicit user approval.
- Tests and benchmark claims must include reproducible commands and actual results.
- Prefer small commits and documented decisions.
- Keep secrets out of GitHub and generated artifacts.
- Preserve MatrixFlow's established networking rather than reimplementing it.

## Definition of a successful first playable slice

A desktop build launches into an original space scene. The user can observe and move a small spacecraft around a clearly massive station. At least several non-player ships follow deterministic routes. A local AI controller can issue a validated fleet or station command. The simulation exposes a readable event/communications feed. The world can be saved, reloaded, and smoke-tested.

This is the first target, not the final scope.
