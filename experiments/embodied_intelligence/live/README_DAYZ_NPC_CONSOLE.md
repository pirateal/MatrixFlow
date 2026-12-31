# MatrixFlow DayZ NPC Console

A Windows PyQt6 front end for the temporary MatrixFlow embodied-intelligence relay.

## What it does

- Uses one complete WebSocket address; there is no password field or separate secret setup.
- The address contains a random, one-run access path generated automatically by the coordinator.
- Selects a visible DayZ/game window and starts the screenshot observer.
- Displays relay and remote perception output.
- Provides optional manually clicked local WASD taps, disabled by default.
- Does not inject into the game, read process memory, bypass anti-cheat, or accept remote keyboard commands.

The workers provide YOLOv8n object detection and screen-space spatial descriptions. They do not yet understand DayZ-specific assets or autonomously plan movement. The WASD pad is a local input-path smoke test, not AI control.

## Launch the test

1. Open the [MatrixFlow single-URL live observer workflow](https://github.com/pirateal/MatrixFlow/actions/workflows/matrixflow-embodied-live-url-auth.yml).
2. Select the `embodied-live-url-auth` branch and click **Run workflow**.
3. Wait for the coordinator job to publish the `mf-ei-bootstrap` artifact.
4. Download the artifact and open `endpoint.txt`. Copy the complete `wss://` address, including the long path.
5. Paste that one address into **WebSocket address** in the Windows console.
6. Select the DayZ window and click **Connect + observe**.
7. Confirm the status changes to relay connected and then remote perception responding.
8. Stop the observer and cancel the Actions workflow after the experiment.

No repository secret or password is required. The workflow generates the random access path automatically for each run and shares it with its own workers.

## Important

The complete WebSocket address is a bearer access link: anyone who obtains it can connect while that temporary runner is alive. Do not post it publicly or include it in screenshots. The relay stops automatically after approximately 25 minutes, or when the workflow is cancelled.

## Safety and limitations

- Start in an offline/private test session, not a public server.
- Manual controls are local, explicit button presses with a short key-down duration. No remote worker can send movement commands in this version.
- The selected game window must remain visible and unobstructed.
