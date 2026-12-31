# Game Engine Evaluation — MatrixFlow Space Command

**Status:** Research complete; implementation spike still required.  
**Decision:** Do not build a custom renderer or full engine yet. Run a short engine spike before locking the production engine.

## Project requirements

The target combines:
- High-quality real-time spacecraft and megastructure visuals.
- Large apparent distances and precise local docking/flight.
- A modular/procedural station with streaming sectors.
- Hundreds or more simulated entities eventually, without requiring every entity to be a fully rendered actor.
- A headless or low-render simulation process.
- External AI services and MatrixFlow worker connectivity.
- Windows desktop observer/pilot client, with Linux build/test automation.
- A practical path for one developer plus delegated AI/runners.

## Candidate assessment

### Unreal Engine 5.x — strongest visual-production candidate

Strengths:
- Mature high-end real-time rendering and cinematic toolchain.
- World Partition supports grid-cell based loading and activation for large worlds.
- Procedural Content Generation (PCG) supports procedural assets and world-building graphs.
- Epic documents world-origin rebasing and large-world facilities.
- C++ and Blueprint options allow a hybrid code/content workflow.
- Official licensing currently states game developers can use the engine free, with a 5% royalty on qualifying lifetime gross product revenue above US$1 million; Epic Games Store revenue is royalty-free. Recheck terms before any release.

Risks:
- Editor/build footprint and hardware demands are significant.
- A massive persistent multiplayer simulation should not be implemented as one giant replicated Unreal world. Keep authoritative simulation and world coordinates independent; stream local presentation regions into the client.
- Dedicated-server and headless build workflows need a prototype before architecture commitment.

### Unity 6 — viable alternative

Strengths:
- Broad ecosystem, C# development, asset ecosystem, and mature deployment options.
- Potentially faster for a compact systems-heavy prototype depending on developer familiarity.

Risks:
- Need a focused spike to validate large-space precision, procedural megastructure generation, headless simulation, and high-entity performance against the exact project requirements.
- Confirm current licensing and package compatibility before committing.

### Godot 4.x — lightweight open-source alternative

Strengths:
- Open-source and lightweight.
- Server APIs can be used directly beneath the scene system.
- Official documentation explicitly describes large-world coordinates for planetary-scale/space simulation.

Risks:
- Large-world coordinate mode increases performance and memory costs.
- High-end visual asset and content ecosystem is smaller than Unreal's.
- Must test visual quality and production tooling against the desired Star Citizen-inspired presentation.

## Provisional recommendation

Start with an **Unreal Engine 5.x client/rendering spike**, while keeping simulation state, AI orchestration, and communications in engine-independent services. The official Unreal documentation describes World Partition for distance-based streaming and PCG for procedural content ranging from assets to entire worlds. These capabilities align well with the station and spacecraft goals.

Do not assume Unreal must own every simulation entity. Use a compact authoritative simulation service for ship state, traffic, station systems, AI intents, persistence, and event history. The Unreal client renders a local view and sends player controls/validated commands.

If the Unreal editor proves too heavy on the available desktop, run a lower-cost Godot prototype in parallel only long enough to compare the same scene and interaction tests. Do not split the long-term project across engines without evidence.

## Required spike

Build the same minimal test in the selected engine:
1. Starfield and one original procedural spherical station exterior.
2. One small spacecraft with chase and cockpit cameras.
3. 20 moving traffic ships using instancing/efficient representation.
4. Basic flight controls and a docking target.
5. A local HTTP/WebSocket bridge to a separate simulation process.
6. A headless build or command-line test.
7. Capture frame time, memory use, startup time, build size, and test reproducibility.

Acceptance:
- Runs on the user's Windows desktop at a practical quality preset.
- Can be launched and smoke-tested without manual editor interaction after initial setup.
- Simulation continues when the visual client is closed.
- Engine client can reconnect and reconstruct the current world view.
- No proprietary asset dependencies are required for the test.

## Architecture rule

Use a simulation coordinate system in meters with double-precision absolute positions or a tested sector/origin-rebasing scheme. Render local coordinates relative to the active observer. Keep world persistence and AI decisions independent from engine object IDs.

## Sources

- Unreal Engine licensing: https://www.unrealengine.com/license
- Unreal Engine World Partition: https://dev.epicgames.com/documentation/unreal-engine/world-partition-in-unreal-engine
- Unreal Engine PCG overview: https://dev.epicgames.com/documentation/en-us/unreal-engine/procedural-content-generation-overview-for-unreal-engine
- Godot large-world coordinates: https://docs.godotengine.org/en/4.5/tutorials/physics/large_world_coordinates.html
- Godot low-level rendering/physics/audio servers: https://docs.godotengine.org/en/4.5/tutorials/performance/using_servers.html
