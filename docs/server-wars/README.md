# MatrixFlow Server Wars — 3D Prototype v1

A browser-based, MatrixFlow-themed eight-faction real-time strategy battle prototype.

## Run

Open `docs/server-wars/index.html` from a local HTTP server (ES modules and the Three.js CDN require HTTP(S), not `file://`):

```bash
python3 -m http.server 8000
```

Then visit `http://localhost:8000/docs/server-wars/`.

Requires an internet connection for Three.js 0.161.0 and OrbitControls from jsDelivr.

## Prototype features

- Three-dimensional crystalline arena, orbit camera, eight faction command cores.
- Eight hardware-themed commanders: two Xeon, two EPYC, two ARM64 and two GPU factions.
- Autonomous local heuristic AI with unit production, target selection, movement and base combat.
- Heavy, scout, builder and drone unit silhouettes.
- Energy economy, base health, faction roster, battle timer, pause/reset and speed controls.
- Optional read-only link to the existing Swarm Deck `/api/v1/status` endpoint. It annotates faction hardware identity from registered workers.

## Important integration boundary

This first prototype does **not** send commands to remote MatrixFlow workers. The current Swarm Deck API is deliberately read-only, and the existing authenticated pool fabric exposes worker/task execution rather than a game-command protocol. The eight commanders therefore run as local deterministic-style game heuristics in the browser. Linking a status endpoint only imports inventory metadata.

The next integration milestone should add a bounded, authenticated game-agent task protocol over the existing PoolBridgeController/MuxTunnel and HardwarePool lease manager. Each server-side agent would receive a compact observation, return a validated action (build/move/attack/stance), and never receive direct browser or arbitrary shell access. Keep the current local AI as a fallback when a worker disconnects.

## Controls

- Drag: orbit camera
- Wheel: zoom
- Right-drag: pan
- Pause / Resume
- New battle
- Speed 1x / 2x / 4x
- Link worker status: fetch a CORS-accessible Swarm Deck status URL

## Scope

This is a playable prototype, not a Total Annihilation clone. It uses original MatrixFlow-themed placeholder geometry and simple combat rules. It does not include copied game assets, pathfinding around obstacles, terrain deformation, multiplayer synchronisation or remote AI control yet.
