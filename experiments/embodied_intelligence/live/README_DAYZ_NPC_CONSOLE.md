# MatrixFlow DayZ NPC Console

A small Windows PyQt6 front end for the existing URL-auth embodied-intelligence observer.

## What it does

- Accepts the private one-run WSS endpoint from the GitHub Actions artifact.
- Selects a visible DayZ/game window.
- Starts windows_observer_path.py and shows relay/perception output.
- Provides optional, manually clicked local WASD taps. These are disabled by default.
- Does not inject into the game, read process memory, automate anti-cheat, or accept remote keyboard commands.

The GitHub workers currently provide YOLOv8n object detection and screen-space spatial descriptions. They do not yet understand DayZ-specific assets or autonomously plan movement. The WASD pad is a local input-path smoke test, not AI control.

## Prerequisites

- Windows 10/11
- Python 3.11+
- A visible, unobstructed DayZ/game window
- The URL-auth workflow from PR #540 merged into main before it can be dispatched from the Actions UI

## Launch

1. After PR #540 is merged, open Actions and select MatrixFlow Embodied Intelligence Live Browser Trial (URL-auth).
2. Select main and choose Run workflow.
3. Wait for the coordinator, vision and spatial jobs to start.
4. Download the mf-ei-bootstrap artifact from that run and open endpoint.txt.
5. Keep the endpoint private. It is the session credential and stops working when the workflow ends.
6. Download the complete experiments/embodied_intelligence/live folder from the same branch into a local folder.
7. Double-click run_dayz_npc_console.bat.
8. Paste the endpoint, select the DayZ window, and click Connect + observe.
9. Confirm the status changes to relay connected and then remote perception responding.
10. For a local input smoke test only, tick the manual-controls checkbox and tap W/A/S/D in a safe test area. Uncheck it or press Emergency release to stop.

## Safety and limitations

- Start in an offline/private test session, not a public server.
- Manual controls are local, explicit button presses with a short 220 ms key-down duration. No remote worker can send movement commands in this version.
- Do not share the endpoint or the Actions artifact.
- The selected game window must remain visible and unobstructed.
- Stop the observer and cancel the Actions workflow after the experiment.
