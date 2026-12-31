# MatrixFlow DayZ NPC Observer v2

## Purpose

A Windows-native, read-only visual observation console for a DayZ window. It captures the visible client window and sends compressed frames through the temporary authenticated MatrixFlow relay. The remote vision worker detects objects; the spatial worker describes their screen-space locations.

The v2 client deliberately contains no keyboard or mouse injection, game-memory access, game-file modification, anti-cheat bypass, or remote command channel.

## Windows installation

Download the `MatrixFlow-DayZ-Observer-v2.zip` artifact from the GitHub Actions workflow:

1. Open **Actions → MatrixFlow DayZ Observer Client Package**.
2. Select the `embodied-live-url-auth` branch and run the workflow.
3. Open the completed run and download the `MatrixFlow-DayZ-Observer-v2` artifact.
4. Extract the ZIP to a normal folder on the Windows desktop.
5. Double-click `run_dayz_npc_console_v2.bat`.

The package contains only the client files. It does not require a Git checkout, so repository filenames that Windows cannot represent do not affect installation.

## Starting a session

1. Start the **MatrixFlow Embodied Intelligence Live Browser Trial** workflow on the same branch.
2. Wait until the coordinator reports that both the vision and spatial modules are ready.
3. Download its `mf-ei-bootstrap` artifact and open `endpoint.txt`.
4. Paste the complete private `wss://` URL into the client.
5. Select the DayZ window and press **START OBSERVATION**.

The URL is a bearer credential. Keep it private. It expires when the temporary runner stops.

## Client v2 features

- Clear connection and handshake states.
- Separate vision and spatial readiness indicators.
- Frame interval, JPEG quality, and image-width controls.
- Live frame count, end-to-end perception latency, and object count.
- Latest detections table with class, confidence, relative screen region, centre, and bounding box.
- Structured telemetry events for reliable GUI updates.
- Automatic reconnect with bounded exponential backoff.
- No game input or control surface.

## Server architecture: current and next

The existing three-runner workflow uses a coordinator relay, a CPU-only YOLO vision worker, and a spatial interpretation worker. The coordinator readiness gate waits for both workers before it reports the system as operational.

The next server revision should preserve this separation while adding:

1. Explicit per-role protocol and capability negotiation.
2. Per-role serialized send queues with bounded queue depth and backpressure.
3. Frame lifecycle IDs: received, accepted by vision, detections produced, spatial result completed, delivered to client.
4. Per-stage deadlines and stale-frame expiry.
5. Worker heartbeats, last-seen timestamps, readiness transitions, and reconnect generations.
6. Idempotent handling of duplicate frame IDs and late results.
7. Structured metrics and health reporting without exposing the session URL.
8. A stable Cloudflare named tunnel only after the temporary-runner model is proven.

The current spatial worker reports screen coordinates, not true DayZ world coordinates. The next intelligence step is temporal tracking across frames, not pretending that screen-space detections are persistent NPC identities. True world-space entity data would require an explicit, supported DayZ server-side mod/telemetry integration using the Enforce Script API and server-authoritative data.

## Important limitation

Cloudflare Quick Tunnels are temporary development endpoints, not a production hosting guarantee. The current three-runner GitHub Actions arrangement is an experiment and stops when its workflow ends.
